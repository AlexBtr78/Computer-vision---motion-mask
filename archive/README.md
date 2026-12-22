# Archived versions

| folder | versions | made from |
|---|---|---|
| [`v1-v5/`](v1-v5/README.md) | V1 to V5 (Report 1) | commit `baece28` |

Rules:

1. A folder here is never edited. `python scripts/versions.py check` compares its files with `SHA256SUMS`, runs its versions, and compares each annotated frame with `scores.csv`.
2. Each folder is complete: code, notebooks, video, labels and scores. Changes to `src/` or to `data/annotations/` cannot alter it.
3. To continue from an archived version, work on the code in `src/` (copy files out of the archive if needed) and give the result a new version name.
4. `python scripts/versions.py archive <name>` makes a new folder from a committed version, records its scores and labels, and runs its notebook.

Why folders instead of branches or tags: every version stays visible and runnable from any checkout, and the active notebook can switch between them. With branches, comparing two versions needs two checkouts, and a branch can move. Git stores identical files once, so the copies hardly increase the download.

Scores recorded on different labels cannot be compared with each other. To compare versions, score them on the current labels with `python scripts/versions.py run <version>`.
