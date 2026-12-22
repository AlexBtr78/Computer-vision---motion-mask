`active.ipynb` runs the active version (see `versions.json`).

The notebooks of Report 1 are now in the archive, unchanged:

| version | notebook |
|---|---|
| V1 | [01_step_by_step.ipynb](../archive/v1-v5/notebooks/01_step_by_step.ipynb) |
| V2 | [02_course_vs_external.ipynb](../archive/v1-v5/notebooks/02_course_vs_external.ipynb) |
| V3 | [03_relief_fusion_objects.ipynb](../archive/v1-v5/notebooks/03_relief_fusion_objects.ipynb) |
| V4 | [04_v4_finale.ipynb](../archive/v1-v5/notebooks/04_v4_finale.ipynb) |
| V5 | [05_approche_libre.ipynb](../archive/v1-v5/notebooks/05_approche_libre.ipynb) |

Course-only versions, whose code is in `src/`:

| version | notebook |
|---|---|
| V6 | [06_v6_eight_point.ipynb](06_v6_eight_point.ipynb) |
| V7 | [07_v7_several_frames.ipynb](07_v7_several_frames.ipynb) |
| V8 | [08_v8_epipolar_search.ipynb](08_v8_epipolar_search.ipynb) |
| V9 | [09_v9_followed_points.ipynb](09_v9_followed_points.ipynb) |

`python notebooks/build_versions.py v9` writes one of them again and runs it. The scores of the development clips
appear when their frames have been fetched (`python scripts/fetch_clips.py --set dev`).
