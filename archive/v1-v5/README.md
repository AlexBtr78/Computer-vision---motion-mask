# V1 to V5: the versions of Report 1

Exact copy of `main` at commit `baece28` (17 December 2026): code, scripts, notebooks, video and labels. Do not edit; new work goes in `src/` under a new version name.

| version | notebook | IoU | static pixels wrongly marked |
|---|---|---|---|
| V1 | [01_step_by_step](notebooks/01_step_by_step.ipynb) | 0.21 | 9.9 % |
| V2 | [02_course_vs_external](notebooks/02_course_vs_external.ipynb) | 0.10 | 2.5 % |
| V3 | [03_relief_fusion_objects](notebooks/03_relief_fusion_objects.ipynb) | 0.75 | 6.2 % |
| V4 | [04_v4_finale](notebooks/04_v4_finale.ipynb) | 0.84 | 3.1 % |
| V4 without network | [04_v4_finale](notebooks/04_v4_finale.ipynb) | 0.09 | 1.2 % |
| V5 | [05_approche_libre](notebooks/05_approche_libre.ipynb) | 0.88 | 1.9 % |

These are the numbers of Report 1, on 18 frames of the hallway video. **Labels:** `data/annotations/hallway/` in this folder, the set of 17 December 2026, in which only persons move. Later label sets (for instance, the lifted plant counted as moving) give other scores for the same masks.

V1 to V5 share one folder because they share one code base and were measured together at this commit.

## Run it again

```bash
pip install -r archive/v1-v5/requirements-scores-04-05.txt      # exact package versions
python scripts/versions.py check                                 # scores of every version, frame by frame
jupyter notebook archive/v1-v5/notebooks/01_step_by_step.ipynb   # see the OpenCV note below
```

**The OpenCV version matters.** OpenCV computes some steps slightly differently from one version to the next. On the 18 real frames V1 changes little (9.9 % of static pixels wrongly marked with 4.13.0, 10.0 % with 5.0.0). On single synthetic scenes the change can be large: in notebook 02, the registration error of V1 on "moyen-texturé" is 3.23 px with 5.0.0 and 1.63 px with 4.13.0. Use a separate environment for each file:

| to get the stored numbers of | install |
|---|---|
| notebooks 01, 02, 03 | `requirements-notebooks-01-03.txt` (OpenCV 5.0.0) |
| notebook 04, scores on the 18 frames, V5 | `requirements-scores-04-05.txt` (OpenCV 4.13.0) |

## What was checked (22 December 2026)

| | result |
|---|---|
| V1, V2, V3, V4, V4 without network on the 18 frames | same scores as Report 1; frame by frame in `scores.csv` |
| notebooks 01, 02, 03 (OpenCV 5.0.0) and 04 (4.13.0) run again | every printed number is the same, except run times |
| V5 without its depth model (row 2 of the table in notebook 05) | IoU 0.76, 1.95 % (recorded: 0.76, 1.94 %) |
| **V5 complete (0.88) and notebook 05** | **not run again**: the depth model could not be downloaded there. The code is unchanged and the stored notebook shows the result. `scores.csv` has no V5 rows for this reason. |

`README_report1.md` is the README of that commit; its paths are relative to this folder. The first state of V1, before its code was tidied, is on the branch `v1-homography-pipeline`.
