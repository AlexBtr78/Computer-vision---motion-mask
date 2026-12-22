"""Write the notebooks that explain V6 to V9, and run them.

    python notebooks/build_versions.py            # all
    python notebooks/build_versions.py v9         # one

Needs nbformat, nbclient, ipykernel and matplotlib.  Only frames of the hallway video are shown."""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent

SETUP = '''import sys, inspect, json
from pathlib import Path
import cv2, numpy as np
import matplotlib.pyplot as plt
from IPython.display import Code, display

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "versions.json").exists())
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import versions as V
%config InlineBackend.figure_format = "jpeg"

frames, gt = V.Frames("hallway"), V.labels("hallway")
gray = lambda i: frames(i)[1]

def source(*objects):
    """The code really used, read from src/."""
    display(Code("\\n\\n".join(inspect.getsource(o) for o in objects), language="python"))

def show(images, titles, cols=2, width=13):
    rows = -(-len(images) // cols)
    fig, ax = plt.subplots(rows, cols, figsize=(width, 0.6 * width / cols * rows), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, im, t in zip(ax.ravel(), images, titles):
        a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap=None if im.ndim == 3 else "magma")
        a.set_title(t, fontsize=9)
    plt.tight_layout(); plt.show()

def paint(img, m, colour=(0, 0, 230)):
    out = img.copy()
    out[m > 0] = (0.45 * out[m > 0] + 0.55 * np.array(colour)).astype(np.uint8)
    return out

def blocks(m, size):
    """One value per block -> one value per pixel."""
    u = np.repeat(np.repeat(m, size, 0), size, 1)
    out = np.zeros(gray(0).shape, u.dtype)
    out[:u.shape[0], :u.shape[1]] = u[:out.shape[0], :out.shape[1]]
    return out

def judged(t, mask):
    """Green: found. Yellow: missed. Red: static but marked. Grey: not scored."""
    im, g, m = frames(t)[0], gt[t], mask > 0
    for area, c in (((g == 1) & m, (0, 200, 0)), ((g == 1) & ~m, (0, 220, 255)), ((g == 0) & m, (0, 0, 230)), (g > 1, (128,) * 3)):
        im = paint(im, area, c)
    return im'''

RESULTS_TEXT = '''## Results

**Hallway**, 18 annotated frames, then the development clips if their frames are on this computer. These videos were used to choose the settings, so the scores are not a validation.

A moving pixel that is **missed** would spoil a later 3D reconstruction. A static pixel **wrongly marked** is only lost for it.'''

RESULTS = '''all_rows, masks = {}, {}
dev = [c for c in json.loads((ROOT / "data/annotations/sets.json").read_text())["sets"]["dev"] if c != "hallway"]
for clip in ["hallway"] + [c for c in dev if (ROOT / "data/clips" / c).exists()]:
    all_rows[clip], m = V.evaluate(VERSION, clip)
    masks.update({(clip, t): x for t, x in m.items()})
    print(f"{clip:12s}", V.summary(all_rows[clip]))'''

SHOW = '''ts = list(gt)
show([judged(t, masks["hallway", t]) for t in ts],
     [f"frame {r['frame']}: " + ("nothing moves" if np.isnan(r["iou"]) else f"IoU {r['iou']:.2f}") for r in all_rows["hallway"]], cols=3)'''

NB = {}

NB["v6"] = ("06_v6_eight_point.ipynb", [
"""# V6: camera motion with the 8-point algorithm

**Goal.** Replace V4's camera model by the fundamental matrix of Lecture 5, and drop the network and every step that no slide calls for. The mask is made of the moving 8x8 blocks, without filling.

| Step | Where it comes from |
|---|---|
| Block matching, both ways | "find matches", Scene geometry I p. 38 |
| Homography of the main plane | course |
| Fundamental matrix, normalized 8-point | course, Lesson 5 p. 25-31 |
| RANSAC | documented method for "reject outliers", Scene geometry I p. 38 |
| Search along the epipolar line | course formula, own use |
| Grey difference as residual error | the course names it for matched points; to justify in the report |
| Against an earlier and a later frame | own rule |

All the rounds: `docs/rounds_8point.md`.""",
SETUP + '''
from motion_mask import fundamental, pipeline_epipolar as P
VERSION, T, STEP = "v6", 220, 3
p = P.EpipolarParams()''',
"""## 1. Matches and homography

Each 8x8 block of frame t is looked for in frame t + 3, then back. A block that does not return within 2 px is dropped. The homography that aligns the images best is kept: it describes one plane, here the walls and the door.""",
'''(reg, field), _ = P.match_pair(gray(T), gray(T + STEP), p)
C = field.centers[field.reliable]
im = frames(T)[0].copy()
for x, y in C:
    cv2.circle(im, (int(x), int(y)), 3, (0, 255, 0), -1)
moved = cv2.warpPerspective(gray(T + STEP), reg.H, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
show([im, cv2.absdiff(gray(T), moved)], [f"{len(C)} reliable blocks out of {len(field.reliable)}", "difference after alignment by H"])
source(P.match_pair)''',
"""**Limit already visible.** Plain walls and clothes give almost no reliable block. V9 comes back to this.

## 2. Fundamental matrix

A static point at any depth satisfies $p'^\\\\top F p = 0$: it lies on its epipolar line. Coordinates are normalized first (centre at 0, mean distance $\\\\sqrt 2$), F is the last singular vector, and its smallest singular value is set to 0. RANSAC keeps the matches that agree.""",
'''source(fundamental.normalize_points, fundamental.eight_point)
ev = P.pair_evidence(gray(T), gray(T + STEP), p, matched=(reg, field))
print("F used" if ev.fund is not None else "too few blocks off the plane: the homography is enough for this pair")''',
"""## 3. Moving blocks

A block is searched along its epipolar line. If its grey levels are found there, it is a static object nearer or farther than the plane. Otherwise it is evidence of motion.""",
'''show([paint(frames(T)[0], ev.relief, (230, 120, 0)), paint(frames(T)[0], ev.evidence)],
     ["blue: off the plane but explained by F (static)", "red: explained by neither H nor F"])
source(P._course_evidence)''',
"""## 4. An earlier and a later frame

The background that a person hides in the other frame also looks different. It is hidden on one side only, so a block must differ from both t - 3 and t + 3.""",
'''r = P.process_frame(gray(T), [gray(T - STEP), gray(T + STEP)], p)
show([paint(frames(T)[0], ev.evidence), judged(T, r.mask)], ["against t + 3 only", "against both: the mask (green found, yellow missed, red wrong)"])
source(P.process_frame)''',
RESULTS_TEXT, RESULTS, SHOW,
"""## Conclusion

- Few static pixels are wrongly marked, but most of each body is missed: only textured parts and borders give evidence. The bodies have to be filled, which V7 does.
- A person who moves along the epipolar line looks like a static object at another depth. Two frames cannot tell them apart."""])

NB["v7"] = ("07_v7_several_frames.ipynb", [
"""# V7: evidence over several frames, then filled bodies

**Goal.** Find whole bodies without a network. Frame t is compared with six frames around it, and the moving blocks are then joined by segments.

| Step | Where it comes from |
|---|---|
| Homographies multiplied to align several frames | course |
| Smooth light correction by least squares | least squares: course; use: own |
| Grey difference as residual error | the course names it for matched points; to justify in the report |
| Past and future, three distances | "temporal consistency", weak support; own rule |
| Long thin straight evidence removed with Hough lines | course tool, own rule |
| Filling by segments r = (1 - m) p + m q | course formula, own use |

All the rounds: `docs/multiframe_log.md`.""",
SETUP + '''
from motion_mask import multiframe as M
from motion_mask.pipeline_multi import register_sequence
VERSION, T, STEP = "v7", 340, 3
p = M.MultiParams()''',
"""## 1. Align the frames

Only consecutive frames (3 apart) are registered. For the others, the homographies are multiplied: $H_{t\\\\to t+6} = H_{t+3\\\\to t+6}\\\\,H_{t\\\\to t+3}$.""",
'''reach = max(p.offsets)
grays = [gray(T + k * STEP) for k in range(-reach, reach + 1)]
Hs, oks, _ = register_sequence(grays)
to = M.compose(Hs, oks, reach, reach)
print("compared with frames:", [T + k * STEP for k in p.offsets for k in (-k, k)])
source(M.compose)''',
"""## 2. Evidence from both sides

For each distance (3, 6 and 12 frames), a block is evidence if it differs from the earlier AND the later frame.""",
'''votes, used, _ = M.gather_evidence(grays, Hs, oks, reach, p)
show([blocks(votes.astype(float), p.block), paint(frames(T)[0], blocks(votes > 0, p.block))],
     ["number of distances that vote for a motion", "evidence"])
source(M.gather_evidence)''',
"""## 3. From evidence to bodies

A block needs at least 10 other moving blocks nearby. Two moving blocks closer than 160 px are then joined by a segment, and a block is inside a body when such segments cross it in 3 of 4 directions. A single convex outline was tried first: it swallowed the gaps between limbs and between people.""",
'''r = M.body_mask(grays, Hs, oks, reach, p)
show([paint(frames(T)[0], blocks(r.evidence, p.block)), judged(T, r.mask)], ["evidence", "mask (green found, yellow missed, red wrong)"])
source(M.supported, M.fill_segments)''',
RESULTS_TEXT, RESULTS, SHOW,
"""## Final test of this version, and why it failed

V7 was frozen (commit 9d8c203) and run once on three unseen clips: IoU 0.27, against 0.32 for V4 without network, with 17.3 % of the static pixels wrongly marked against 11.0 %. The gain did not carry over.

**Cause.** One homography describes one plane. On lab-coat, where nothing moves, 70 % of the static blocks were more than 2 px away from where it puts them, and 12 % with F. V8 answers this. The three clips have been development clips since then."""])

NB["v8"] = ("08_v8_epipolar_search.ipynb", [
"""# V8: static objects at any depth

**Goal.** Repair V7's failure: near static objects were marked as moving because one homography describes one plane only. V8 lets each static point shift along its epipolar line.

| Step | Where it comes from |
|---|---|
| Block matching, homography | as V6 |
| F by normalized 8-point, RANSAC | course; documented method for "reject outliers" |
| Search along l' = F p | course formula, own use |
| Threshold relative to local texture | own rule |
| Past and future, two distances | own rule |
| Filling by segments | course formula, own use |

All the rounds: `docs/v8_log.md`.""",
SETUP + '''
from motion_mask import pipeline_v8 as M
VERSION, T, STEP = "v8", 220, 3
v = M.V8(gray, frames.n, STEP)''',
"""## 1. Camera motion between two frames

The homography comes from the block matches. F is added when enough blocks are off the plane but on their epipolar line. The shifts of those blocks give the range to search.""",
'''g = v.geometry(T, T + STEP)
print(f"H aligns {100 * g.share:.0f} % of the textured blocks. F " + ("used, shifts from %.0f to %.0f px" % g.shifts if g.F is not None else "not needed for this pair"))
source(M.pair_geometry)''',
"""## 2. What the camera motion does not explain

Each window of 6 px is compared at the place H gives, then at every shift along its epipolar line. The smallest difference is kept. The threshold grows with the texture, because half a pixel of error on a sharp edge already makes a large difference.""",
'''level = M.texture_level(gray(T), v.p)
diff, seen = M.residual(gray(T), gray(T + STEP), g, v.p)
over = M._excess(diff, seen, level, v.p)
show([blocks(diff.astype(float), v.p.block), blocks(np.clip(over, 0, 3).astype(float), v.p.block)],
     ["smallest difference (grey levels)", "in units of the threshold: above 1 is evidence"])
source(M.residual, M._excess)''',
"""## 3. Mask

Evidence must hold against the past and the future, 3 or 6 frames away. During a fast pan, a closer frame is used. Bodies are filled by segments, as in V7.""",
'''r = v.mask(T)
print("compared with frames", r.used)
show([paint(frames(T)[0], blocks(r.evidence, v.p.block)), judged(T, r.mask)], ["evidence", "mask (green found, yellow missed, red wrong)"])
source(M.V8.mask)''',
RESULTS_TEXT, RESULTS, SHOW,
"""## Conclusion

- Static objects at other depths are no longer marked, and the development clips improve a lot over V7. The hallway gets worse.
- The review of the videos found two faults. V8 **reacts mostly to sudden movement**: it only looks 0.2 s away, and a slow body barely shifts in that time. And its **outline is too wide**: windows of 6 px and blocks of 4 px add a rim around bodies. V9 works on both."""])

NB["v9"] = ("09_v9_followed_points.ipynb", [
"""# V9: followed points say what moves, pixels say where it ends

**Goal.** Repair the two faults found in V8: it reacts mostly to sudden movement, and its masks are wider than the bodies.

| Step | Where it comes from |
|---|---|
| Corner points followed by Lucas-Kanade, forward and back | documented method for "find matches / tracking", Scene geometry I p. 38 |
| Homography, F by normalized 8-point | course |
| RANSAC | documented method for "reject outliers", p. 38 |
| Votes of a point over its whole track | "temporal consistency" p. 58, weak support; own rule |
| Pixel comparison along the epipolar lines | as V8 |
| Rules that combine points and pixels | own rules |
| Filling by segments | course formula, own use |

No slide asks for an object outline. Here it comes from where the pixel comparison stops. All the rounds, failures included: `docs/v9_log.md`.""",
SETUP + '''
from motion_mask import tracks as K, pipeline_v9 as M
VERSION, T, STEP = "v9", 220, 3
v = M.V9(gray, frames.n, STEP)          # reads the whole video once
lengths = np.bincount(np.concatenate([ids for ids, _ in v.tracks]).astype(int))
print(f"{len(lengths)} points followed, for {np.median(lengths):.0f} frames (median), {np.percentile(lengths, 90):.0f} or more for one in ten")''',
"""## 1. Follow points instead of matching blocks

In the hallway, reliable block matches cover 2 % of the background and 7 % of the people. That is why slow people were missed. Corners taken in every part of the image, plain areas included, and followed by Lucas-Kanade cover 62 % and 77 %. A point is kept only if following it back returns within 1 px.""",
'''ids, x = v.tracks[T]
im = frames(T)[0].copy()
where = dict(zip(*v.tracks[T + 12]))
for i, q in zip(ids, x):
    if i in where:
        cv2.line(im, tuple(int(c) for c in q), tuple(int(c) for c in where[i]), (0, 200, 255), 1)
    cv2.circle(im, tuple(int(c) for c in q), 1, (0, 255, 0), -1)
show([frames(T)[0], im], [f"frame {T}", "followed points (green) and their path over the next 12 frames"])
source(K.new_corners, K.follow)''',
"""## 2. Does a point move by itself?

For two frames, H and F are estimated from the points with RANSAC. A point moves if it leaves its epipolar line, or if it shifts along it out of the range of the static points. The test is repeated at 3, 6, 12 and 21 frames along the whole track. A slow person can show no motion over 3 frames and a clear one over 21. This helps only the points that last: half of them are lost within a few frames and replaced.""",
'''score = v.move / np.maximum(v.total, 1e-9)
def dots(t, values):
    im = frames(t)[0] // 2
    for q, s in zip(v.tracks[t][1], values):
        cv2.circle(im, tuple(int(c) for c in q), 3, (0, 0, 255) if s else (255, 130, 0), -1)
    return im
c = K.camera_motion(v.tracks[T], v.tracks[T + 3], v.p.tracks)
one = dict(zip(c.ids, K.moves(c, v.p.tracks)))
show([dots(T, [one.get(i, False) for i in ids]), dots(T, score[ids] > v.p.moving_point)],
     ["one comparison, 3 frames apart (red: moves)", "votes over the whole track"])
source(K.moves, K.track_votes)''',
"""## 3. Pixel comparison, for the outline

This is V8's comparison on 2 px blocks, with one more rule: **a textured block that the camera motion explains in at least one of the compared frames is static.** It removes much of the rim around bodies, which is background that the body hides in only some frames.""",
'''level = M.texture_level(gray(T), v.p)
ev, (static, _), used = v.pixel_evidence(T, level)
print("compared with frames", used)
show([paint(frames(T)[0], blocks(ev, v.p.block)), paint(frames(T)[0], blocks(static, v.p.block), (255, 130, 0))],
     ["pixel evidence of motion", "blue: textured and explained at least once, so static"])
source(M.V9.pixel_evidence)''',
"""## 4. Put the two together

- Pixel evidence decides where it is available, except next to a static point.
- Where moving points show a body but the pixels see little of it (a slow body), the points fill it in. The outline is looser there.
- A moving point needs 12 other moving points nearby.
- Last, filling by segments, as in V7 and V8 but shorter.""",
'''r = v.mask(T)
show([frames(T)[0], judged(T, r.mask)], [f"frame {T}", "mask (green found, yellow missed, red wrong)"])
source(M.V9.mask)''',
RESULTS_TEXT, RESULTS, SHOW,
"""## Compared with V8""",
'''rows8 = {clip: V.evaluate("v8", clip)[0] for clip in all_rows}
print(f"{'':12s}{'IoU V8':>8s}{'V9':>6s}{'missed % V8':>14s}{'V9':>5s}{'wrong % V8':>13s}{'V9':>6s}")
for clip in all_rows:
    a, b = rows8[clip], all_rows[clip]
    print(f"{clip:12s}{V.mean(a, 'iou'):8.2f}{V.mean(b, 'iou'):6.2f}{100 * (1 - V.mean(a, 'recall')):14.0f}{100 * (1 - V.mean(b, 'recall')):5.0f}"
          f"{V.mean(a, 'fp_static'):13.1f}{V.mean(b, 'fp_static'):6.1f}")''',
"""## Conclusion

- **Better:** slow people are found in several hallway frames where V8 saw nothing, and the scores rise on average, for less time per pair.
- **Not solved:** most of the moving pixels of the hallway are still missed. Plain dark clothes during a fast pan (frames 460, 500), the crouching person (780) and the lifted plant (840) stay out of the mask.
- **Outline:** still loose where a body stands before a plain wall, because the pixel comparison sees no difference there.
- **Cost of the votes:** they use the whole track, so the video must be read before the first mask. V9 does not run live.
- **Validation:** the unseen test clips have not been used. These scores are development scores."""])


def build(name):
    file, cells = NB[name]
    nb = nbf.v4.new_notebook(metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    markdown = lambda c: c.startswith(("#", "**"))
    nb.cells = [(nbf.v4.new_markdown_cell(c.replace("\\\\", "\\")) if markdown(c) else nbf.v4.new_code_cell(c)) for c in cells]
    for i, c in enumerate(nb.cells):
        c["id"] = f"{name}-{i}"
    try:
        NotebookClient(nb, timeout=1200, resources=dict(metadata=dict(path=str(HERE)))).execute()
    finally:
        nbf.write(nb, HERE / file)
    print(file)


if __name__ == "__main__":
    for name in sys.argv[1:] or NB:
        build(name)
