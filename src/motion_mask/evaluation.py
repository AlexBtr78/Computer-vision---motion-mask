"""Synthetic ground truth and metrics.

A static 'world' image (a real frame of the video) is seen through a known camera motion G_t,
and a moving object (known mask) is pasted into the world at each time.  Everything the
methods estimate can then be compared with the truth:

    view_t(x)  = world_t(G_t x)                (cv2.warpPerspective with WARP_INVERSE_MAP)
    H_gt(t)    = G_{t+1}^{-1} G_t              (pixel of view t -> pixel of view t+1, static point)
    mask_gt(t) = object mask of time t seen in view t

Not a real scene: the world is planar (an homography explains it exactly), which is the
favourable case for every method; real parallax is only visible on the real video.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Scenario:
    name: str
    tx: float = 4.0            # camera translation per frame (px)
    ty: float = 1.0
    rot_deg: float = 0.3       # rotation per frame
    zoom: float = 0.002        # relative scale change per frame
    persp: float = 3e-5        # projective term (h31) per frame
    obj_speed: tuple = (5.0, 1.0)   # object motion in the world, px per frame
    obj_kind: str = "textured"      # 'textured' | 'uniform'
    obj_size: tuple = (80, 170)     # w, h
    noise: float = 1.5
    exposure: float = 0.03          # relative gain jitter per frame
    n_frames: int = 7
    seed: int = 0


def _camera(sc: Scenario, t: int, shape) -> np.ndarray:
    h, w = shape
    c = np.array([w / 2, h / 2])
    a = np.deg2rad(sc.rot_deg * t)
    s = 1.0 + sc.zoom * t
    R = np.array([[s * np.cos(a), -s * np.sin(a)], [s * np.sin(a), s * np.cos(a)]])
    G = np.eye(3)
    G[:2, :2] = R
    G[:2, 2] = c - R @ c + np.array([sc.tx * t, sc.ty * t])
    P = np.eye(3)
    P[2, 0] = sc.persp * t
    P[2, 1] = 0.5 * sc.persp * t
    # projective term about the image centre
    T = np.eye(3); T[:2, 2] = c
    Ti = np.eye(3); Ti[:2, 2] = -c
    return G @ (T @ P @ Ti)


def _object_sprite(sc: Scenario, texture_src: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    w, h = sc.obj_size
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 5), (w // 3, h // 6), 0, 0, 360, 255, -1)          # head
    cv2.rectangle(m, (w // 8, h // 3), (7 * w // 8, int(0.62 * h)), 255, -1)         # torso
    cv2.rectangle(m, (w // 5, int(0.6 * h)), (4 * w // 5, h - 2), 255, -1)           # legs
    if sc.obj_kind == "uniform":
        yy = np.linspace(0, 1, h)[:, None]
        img = (70 + 25 * yy + 0 * np.zeros((1, w))).astype(np.float32)
    else:
        th, tw = texture_src.shape
        y0 = int(rng.integers(0, th - h)); x0 = int(rng.integers(0, tw - w))
        img = texture_src[y0:y0 + h, x0:x0 + w].astype(np.float32)
        img = cv2.normalize(img, None, 40, 200, cv2.NORM_MINMAX)
    return img, m


def make_sequence(base_gray: np.ndarray, texture_src: np.ndarray, sc: Scenario):
    """Returns dict(frames, gt_masks, Hs_gt, Gs)."""
    rng = np.random.default_rng(sc.seed)
    h, w = base_gray.shape
    sprite, smask = _object_sprite(sc, texture_src, rng)
    sh, sw = smask.shape
    x0 = w * 0.30; y0 = h * 0.20
    Gs = [_camera(sc, t, (h, w)) for t in range(sc.n_frames)]
    frames, gts = [], []
    for t in range(sc.n_frames):
        world = base_gray.astype(np.float32).copy()
        omask = np.zeros((h, w), np.uint8)
        px = int(round(x0 + sc.obj_speed[0] * t)); py = int(round(y0 + sc.obj_speed[1] * t))
        xs, ys = max(px, 0), max(py, 0)
        xe, ye = min(px + sw, w), min(py + sh, h)
        if xe > xs and ye > ys:
            sub_m = smask[ys - py:ye - py, xs - px:xe - px]
            sub_i = sprite[ys - py:ye - py, xs - px:xe - px]
            soft = cv2.GaussianBlur(sub_m.astype(np.float32) / 255, (0, 0), 1.0)
            world[ys:ye, xs:xe] = soft * sub_i + (1 - soft) * world[ys:ye, xs:xe]
            omask[ys:ye, xs:xe] = sub_m
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        view = cv2.warpPerspective(world, Gs[t], (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
        gm = cv2.warpPerspective(omask, Gs[t], (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        gain = 1.0 + sc.exposure * rng.standard_normal()
        view = view * gain + sc.noise * rng.standard_normal(view.shape)
        frames.append(np.clip(view, 0, 255).astype(np.uint8))
        gts.append(gm > 0)
    Hs = [np.linalg.inv(Gs[t + 1]) @ Gs[t] for t in range(sc.n_frames - 1)]
    return dict(frames=frames, gt_masks=gts, Hs_gt=Hs, Gs=Gs)


def h_error(H_est: np.ndarray, H_gt: np.ndarray, shape, n: int = 5) -> tuple[float, float]:
    """Mean and max distance (px) between the two mappings over an n x n grid of pixels."""
    h, w = shape
    xs, ys = np.meshgrid(np.linspace(0, w - 1, n), np.linspace(0, h - 1, n))
    P = np.stack([xs.ravel(), ys.ravel(), np.ones(n * n)])
    a = H_est @ P; a = a[:2] / a[2]
    b = H_gt @ P; b = b[:2] / b[2]
    d = np.linalg.norm(a - b, axis=0)
    return float(d.mean()), float(d.max())


def mask_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    p = pred > 0; g = gt > 0
    tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
    iou = tp / max(1, tp + fp + fn)
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return dict(iou=iou, precision=prec, recall=rec, f1=f1)


# ---------------------------------------------------------------------------
# Scenes with relief: several planes at different depths (plane-induced homographies)
# ---------------------------------------------------------------------------
SPRITE = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "person_sprite.png"


@dataclass
class Scene3D:
    """Camera K[R|t] moving in front of a layered scene (course: x~ ~ K[R|t]X).

    Layers (all fronto-parallel in frame 0, plane z = Z):
      * background  : the real frame, at Z_bg;
      * static poles : vertical textured strips at Z_fg (closer: parallax);
      * moving object: real person cut-out (or a textured / uniform shape) at Z_obj,
                       translating by obj_speed (metres per frame) in its plane.
    Every layer moves between frames by its own plane-induced homography
    H_Pi(t) = K (R_t + t_t n^T / Z) K^-1, so the static poles do NOT follow the background
    homography: this is the relief that a single H cannot explain.
    """
    name: str
    cam_t: tuple = (0.03, 0.0, 0.0)      # camera centre displacement per frame (m) in frame-0 axes
    yaw_deg: float = 0.15                # rotation per frame
    pitch_deg: float = 0.05
    f: float = 500.0
    Z_bg: float = 4.0
    Z_fg: float = 1.6
    poles: tuple = ((470, 16), (540, 10), (150, 12))   # (x, width) in frame-0 pixels
    Z_obj: float = 2.5
    obj_speed: tuple = (0.04, 0.0)       # m per frame in the object's plane
    obj_kind: str = "person"             # 'person' | 'textured' | 'uniform'
    obj_height: int = 180
    noise: float = 1.5
    exposure: float = 0.03
    n_frames: int = 7
    seed: int = 0


def _rot(yaw, pitch):
    a, b = np.deg2rad(yaw), np.deg2rad(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Ry @ Rx


def plane_homography(K, R, t, Z):
    """H_Pi = K (R + t n^T / d) K^-1 for the plane n = (0, 0, 1), d = Z of frame 0."""
    n = np.array([0.0, 0.0, 1.0])
    return K @ (R + np.outer(t, n) / Z) @ np.linalg.inv(K)


def _sprite(sc: Scene3D, texture_src, rng):
    if sc.obj_kind == "person" and SPRITE.exists():
        rgba = cv2.imread(str(SPRITE), cv2.IMREAD_UNCHANGED)
        s = sc.obj_height / rgba.shape[0]
        rgba = cv2.resize(rgba, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        return img, rgba[..., 3].astype(np.float32) / 255
    old = Scenario("x", obj_kind="textured" if sc.obj_kind == "person" else sc.obj_kind,
                   obj_size=(int(sc.obj_height * 0.45), sc.obj_height))
    img, m = _object_sprite(old, texture_src, rng)
    return img, cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.0)


def make_scene3d(base_gray: np.ndarray, texture_src: np.ndarray, sc: Scene3D):
    """Returns dict(frames, gt_masks, Hs_gt (background plane), Hs_fg, static_parallax masks)."""
    rng = np.random.default_rng(sc.seed)
    h, w = base_gray.shape
    K = np.array([[sc.f, 0, w / 2], [0, sc.f, h / 2], [0, 0, 1.0]])
    # static poles layer (frame-0 pixels): textured strips from another frame, dark edges
    pole_img = np.zeros((h, w), np.float32)
    pole_a = np.zeros((h, w), np.float32)
    for x, pw in sc.poles:
        strip = texture_src[:, (x * 7) % (w - pw):(x * 7) % (w - pw) + pw].astype(np.float32)
        # labels / cable ties: random (non periodic) bands, so that blocks can be matched
        seg_len = rng.integers(3, 9, size=h)
        bands = np.repeat(rng.uniform(-30, 30, size=h), seg_len)[:h, None]
        pole_img[:, x:x + pw] = 0.35 * strip + 40 + bands          # dark, textured in 2D
        pole_a[:, x:x + pw] = 1.0
    pole_a = cv2.GaussianBlur(pole_a, (0, 0), 0.8)
    spr, spr_a = _sprite(sc, texture_src, rng)
    sh, sw = spr_a.shape
    x0, y0 = w * 0.30, h - sh - 5.0

    Hb, Hf, Ho = [], [], []
    frames, gts, statics = [], [], []
    for t in range(sc.n_frames):
        R = _rot(sc.yaw_deg * t, sc.pitch_deg * t)
        c = np.array(sc.cam_t) * t
        tt = -R @ c
        Hb.append(plane_homography(K, R, tt, sc.Z_bg))
        Hf.append(plane_homography(K, R, tt, sc.Z_fg))
        Ho.append(plane_homography(K, R, tt, sc.Z_obj))
        # object in its plane at time t (frame-0 pixel coordinates)
        oimg = np.zeros((h, w), np.float32); oa = np.zeros((h, w), np.float32)
        px = int(round(x0 + sc.f * sc.obj_speed[0] * t / sc.Z_obj))
        py = int(round(y0 + sc.f * sc.obj_speed[1] * t / sc.Z_obj))
        xs, ys, xe, ye = max(px, 0), max(py, 0), min(px + sw, w), min(py + sh, h)
        if xe > xs and ye > ys:
            oimg[ys:ye, xs:xe] = spr[ys - py:ye - py, xs - px:xe - px]
            oa[ys:ye, xs:xe] = spr_a[ys - py:ye - py, xs - px:xe - px]
        warp = lambda im, H, interp=cv2.INTER_LINEAR: cv2.warpPerspective(
            im, H, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
        view = warp(base_gray.astype(np.float32), Hb[t])
        o_i, o_a = warp(oimg, Ho[t]), cv2.warpPerspective(oa, Ho[t], (w, h))
        view = o_a * o_i + (1 - o_a) * view
        p_i, p_a = warp(pole_img, Hf[t]), cv2.warpPerspective(pole_a, Hf[t], (w, h))
        view = p_a * p_i + (1 - p_a) * view
        gain = 1.0 + sc.exposure * rng.standard_normal()
        view = view * gain + sc.noise * rng.standard_normal(view.shape)
        frames.append(np.clip(view, 0, 255).astype(np.uint8))
        gts.append((o_a > 0.5) & (p_a < 0.5))
        statics.append(p_a > 0.5)
    Hs = [Hb[t + 1] @ np.linalg.inv(Hb[t]) for t in range(sc.n_frames - 1)]
    Hs_fg = [Hf[t + 1] @ np.linalg.inv(Hf[t]) for t in range(sc.n_frames - 1)]
    # true epipole in frame t+1: image of the camera centre of frame t, e ~ K t (course: x~ ~ K[R|t]X)
    eps = []
    for t in range(sc.n_frames - 1):
        R1 = _rot(sc.yaw_deg * (t + 1), sc.pitch_deg * (t + 1))
        e = K @ (R1 @ (np.array(sc.cam_t) * t) - R1 @ (np.array(sc.cam_t) * (t + 1)))
        n = np.linalg.norm(e)
        eps.append(e / n if n > 0 else np.full(3, np.nan))     # no translation: no epipole
    return dict(frames=frames, gt_masks=gts, Hs_gt=Hs, Hs_fg=Hs_fg, static_parallax=statics, epipoles=eps)


# ---------------------------------------------------------------------------
# Real videos: semi-manual ground truth (data/annotations/<clip>)
# ---------------------------------------------------------------------------
ANNOTATIONS = Path(__file__).resolve().parents[2] / "data" / "annotations"


def load_real_gt(clip: str = "hallway"):
    """{frame index: uint8 label map} (0 static, 1 moving, 2-3 ignored)."""
    return {int(p.stem.split("_")[1]): cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            for p in sorted((ANNOTATIONS / clip).glob("gt_*.png"))}


def real_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    """IoU / precision / recall on the scored pixels; fp_static = wrongly marked share of the
    static pixels (in %), which also covers frames without any moving person."""
    care = gt <= 1
    p = (pred > 0) & care
    g = gt == 1
    tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g & care).sum())
    out = dict(iou=tp / max(1, tp + fp + fn) if g.any() else np.nan,
               precision=tp / max(1, tp + fp) if (tp + fp) else np.nan,
               recall=tp / max(1, tp + fn) if g.any() else np.nan,
               fp_static=100.0 * fp / max(1, int((care & ~g).sum())))
    return out


# ---------------------------------------------------------------------------
# Bodies filmed over a window of frames (choice of the settings of multiframe.py)
# ---------------------------------------------------------------------------
@dataclass
class BodyScene:
    """Layered scene (as Scene3D) seen by a trembling hand-held camera for n_frames.

    The moving body translates, leans about its feet (rotation) and sways (shear: the feet stay
    in place).  An optional second person stands still, closer than the wall: it has parallax and
    must stay out of the mask.  Scored frame: the middle one."""
    name: str
    cam_t: tuple = (0.01, 0.0, 0.0)      # steady camera displacement per frame (m)
    shake_m: float = 0.004               # random camera displacement per frame (m) ...
    shake_deg: float = 0.25              # ... and rotation (deg)
    walk: tuple = (0.0, 0.0)             # body translation per frame (m)
    lean_deg: float = 0.0                # rotation about the feet, per frame
    sway: float = 0.0                    # amplitude of the shear (px sideways per px of height)
    height: int = 260
    x: float = 0.35                      # position of the feet (fraction of the width)
    static_person: bool = True
    moving: bool = True                  # False: nobody moves, every detection is an error
    f: float = 500.0
    Z_bg: float = 4.0
    Z_fg: float = 2.2
    Z_obj: float = 2.8
    poles: tuple = ((560, 14), (60, 10))
    walls: tuple = (0.14, 0.80)          # side walls: left of / right of these fractions of the width ...
    Z_wall: float = 3.0                  # ... closer than the background: straight borders with parallax
    light: float = 6.0                   # slow change of the light across the image (grey levels)
    noise: float = 1.5
    exposure: float = 0.02
    n_frames: int = 13
    seed: int = 0


def make_body_scene(base_gray: np.ndarray, texture_src: np.ndarray, sc: BodyScene):
    """Returns dict(frames, gt (bool mask of the middle frame), Hs_gt, t)."""
    rng = np.random.default_rng(sc.seed)
    h, w = base_gray.shape
    K = np.array([[sc.f, 0, w / 2], [0, sc.f, h / 2], [0, 0, 1.0]])
    rgba = cv2.imread(str(SPRITE), cv2.IMREAD_UNCHANGED)
    s = sc.height / rgba.shape[0]
    rgba = cv2.resize(rgba, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    spr = cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    alp = rgba[..., 3].astype(np.float32) / 255
    sh, sw = alp.shape

    def place(A):
        put = lambda im: cv2.warpAffine(im, A[:2].astype(np.float64), (w, h), flags=cv2.INTER_LINEAR)
        return put(spr * alp), put(alp)

    pole_img, pole_a = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for x, pw in sc.poles:
        x0 = (x * 7) % (w - pw)
        bands = np.repeat(rng.uniform(-30, 30, size=h), rng.integers(3, 9, size=h))[:h, None]
        pole_img[:, x:x + pw] = 0.35 * texture_src[:, x0:x0 + pw] + 40 + bands
        pole_a[:, x:x + pw] = 1
    # side walls: plain, softly shaded (as in the hallway), one straight border each
    wall_img, wall_a = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    if sc.walls:
        xs = np.arange(w)
        for sel in (xs < sc.walls[0] * w, xs >= sc.walls[1] * w):
            lo, hi = rng.uniform(60, 200, 2)
            wall_img[:, sel] = np.linspace(lo, hi, sel.sum())
            wall_a[:, sel] = 1
        wall_a = cv2.GaussianBlur(wall_a, (0, 0), 0.8, borderType=cv2.BORDER_REPLICATE)
        wall_img *= wall_a
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx, gy = gx / w - 0.5, gy / h - 0.5
    lit = np.zeros(3)
    feet = np.array([[1, 0, -sw / 2], [0, 1, -sh], [0, 0, 1.0]])          # origin at the feet
    mirror = np.diag([-1.0, 1.0, 1.0])
    stand = lambda px, B: np.array([[1, 0, px], [0, 1, h - 4], [0, 0, 1.0]]) @ B @ feet
    still = place(stand((sc.x + 0.36) * w, mirror)) if sc.static_person else None
    phase = rng.uniform(0, 2 * np.pi)
    mid = sc.n_frames // 2
    pos, ang = np.zeros(3), np.zeros(2)
    frames, Hb, gt = [], [], None
    for t in range(sc.n_frames):
        if t:
            pos = pos + np.array(sc.cam_t) + sc.shake_m * rng.standard_normal(3)
            ang = ang + sc.shake_deg * rng.standard_normal(2)
        R = _rot(*ang)
        tt = -R @ pos
        Hz = lambda Z: plane_homography(K, R, tt, Z)
        a = np.deg2rad(sc.lean_deg * (t - mid))
        shear = sc.sway * np.sin(phase + 0.5 * t)
        B = np.array([[np.cos(a), -np.sin(a) + shear, 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
        d = sc.f / sc.Z_obj * np.array(sc.walk) * (t - mid)
        if not sc.moving:
            B, d = np.eye(3), np.zeros(2)
        A = stand(sc.x * w + d[0], B)
        A[1, 2] += d[1]
        view = cv2.warpPerspective(base_gray.astype(np.float32), Hz(sc.Z_bg), (w, h), borderMode=cv2.BORDER_REPLICATE)
        cover = np.zeros((h, w), np.float32)
        layers = [(wall_img, wall_a, sc.Z_wall)] if sc.walls else []
        for img, al, Z in layers + ([(*still, sc.Z_obj)] if still else []) + [(*place(A), sc.Z_obj), (pole_img, pole_a, sc.Z_fg)]:
            edge = cv2.BORDER_REPLICATE if Z == sc.Z_wall else cv2.BORDER_CONSTANT
            i_, a_ = (cv2.warpPerspective(m, Hz(Z), (w, h), borderMode=edge) for m in (img, al))
            view = i_ + (1 - a_) * view
            body = Z == sc.Z_obj
            cover = a_ if body else cover * (1 - a_)
        lit = 0.8 * lit + 0.6 * rng.standard_normal(3)
        view = view + sc.light * (lit[0] * gx + lit[1] * gy + 2 * lit[2] * (gx * gx - 0.08))
        view = view * (1 + sc.exposure * rng.standard_normal()) + sc.noise * rng.standard_normal(view.shape)
        frames.append(np.clip(view, 0, 255).astype(np.uint8))
        Hb.append(Hz(sc.Z_bg))
        if t == mid:
            gt = (cover > 0.5) if sc.moving else np.zeros((h, w), bool)
    return dict(frames=frames, gt=gt, t=mid, Hs_gt=[Hb[i + 1] @ np.linalg.inv(Hb[i]) for i in range(sc.n_frames - 1)])
