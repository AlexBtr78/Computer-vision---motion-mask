"""Builds notebooks/02_course_vs_external.ipynb"""
import sys
import nbformat as nbf
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md

C = []
C.append(md(r"""# Méthodes du cours + tes idées **vs** méthodes extérieures

Le notebook 01 a déroulé la pipeline v1 (OpenCV : Lucas-Kanade + RANSAC + flot de Farneback). Ici on la compare à une chaîne qui **n'utilise ni RANSAC ni flot optique**, bâtie sur le cours et sur trois idées :

- 🟦 **Cours** (*Scene Geometry I / II*) : coordonnées homogènes, droites $l=(a,b,c)$, transformée de Hough, hiérarchie des transformations 2D, `simplest adequate model`, composition par produit matriciel, $l' = H^{-T} l$.
- 🟧 **Extérieur** : OpenCV (Lucas-Kanade, RANSAC, Farneback), morphologie.
- 💡 **Idée** : les trois idées du projet. 1) contours → droites → $H$ ; 2) paquets de pixels (blocs) → $H$ ; 3) objets entiers + lissage sur plusieurs frames.
- ⚠️ **Hors cours mais écrit à la main** : Sobel, suppression des non-maxima, hystérésis, estimation robuste (pondération de Tukey). Ce n'est ni dans les diapos ni dans OpenCV ici, à signaler dans le Rapport 2 plutôt qu'à cacher.

**Plan** : 1. contours · 2. droites (Hough) · 3. $H$ par les droites · 4. $H$ par les blocs · 5. comparaison des recalages · 6. masques · 7. lissage temporel · 8. banc d'essai à vérité terrain · 9. verdict.

Chaque chiffre vient d'une exécution réelle ; ce qui échoue est montré tel quel."""))

C.append(code(r"""import sys, time
from pathlib import Path
import cv2, numpy as np
import matplotlib.pyplot as plt

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from motion_mask import Params, process_pair
from motion_mask.registration import register_frames, map_points
from motion_mask.edges import detect_edges
from motion_mask.lines import hough_lines, transform_lines, vanishing_points
from motion_mask.blocks import block_match
from motion_mask.registration_course import register_lines, register_blocks, register_course
from motion_mask.mask_course import MaskParams, seeds_from_difference, mask_from_seeds, complete_with_edges
from motion_mask.pipeline_course import process_pair_course, register_pair
from motion_mask.temporal import vote
from motion_mask.flow import homography_flow

plt.rcParams["figure.dpi"] = 75
VIDEO = ROOT / "data/raw/indoor_hallway_handheld_30s.mp4"
FRAME_A, STEP, WIDTH = 70, 6, 640

def load_frame(idx):
    cap = cv2.VideoCapture(str(VIDEO)); cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read(); assert ok
    s = WIDTH / f.shape[1]
    small = cv2.resize(f, (WIDTH, round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
img_a, gray_a = load_frame(FRAME_A); img_b, gray_b = load_frame(FRAME_A + STEP)
h, w = gray_a.shape
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].imshow(rgb(img_a)); ax[0].set_title(f"A = frame {FRAME_A}")
ax[1].imshow(rgb(img_b)); ax[1].set_title(f"B = frame {FRAME_A+STEP}")
for a_ in ax: a_.axis("off")
plt.show()"""))

C.append(md(r"""## 1. 💡 Contours : points forts de l'image (idée 1)

On cherche les endroits où l'intensité change vite : le gradient $\nabla I$ (Sobel), puis on garde les crêtes (suppression des non-maxima) et on relie les contours avec deux seuils (hystérésis). Les arêtes d'une porte, d'un mur ou d'un cadre sont des **droites** dans l'image : c'est ce que le cours sait manipuler.

⚠️ Sobel, NMS et hystérésis ne sont **pas** dans les diapos ; ils sont codés à la main dans `edges.py` (aucun appel à `cv2.Canny`)."""))
C.append(code(r"""t0 = time.time(); ea = detect_edges(gray_a); dt = time.time() - t0
eb = detect_edges(gray_b)
print(f"{ea.edges.sum()} pixels de contour ({100*ea.edges.mean():.1f} %) en {1000*dt:.0f} ms")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].imshow(np.clip(ea.mag * 4, 0, 255), cmap="gray"); ax[0].set_title("norme du gradient")
ax[1].imshow(ea.edges, cmap="gray"); ax[1].set_title("contours (NMS + hystérésis)")
for a_ in ax: a_.axis("off")
plt.show()"""))

C.append(md(r"""## 2. 🟦 Droites par transformée de Hough (cours)

Cours : une droite est un vecteur homogène $l=(a,b,c)$, un point $\tilde x$ est dessus si $l^\top\tilde x=0$ ; en paramètres $\rho = x\cos\theta + y\sin\theta$. Chaque pixel de contour vote pour les droites qui passent par lui ; les pics sont les droites dominantes. Ici le vote est **orienté** (on utilise la direction du gradient, donc on sait de quel côté est le clair), ce qui permet d'apparier plus tard une droite de A avec la même droite de B sans ambiguïté.

Deux droites se coupent en $\tilde x = l_1\times l_2$ ; les droites parallèles du monde se coupent au **point de fuite** (cours : $p_\infty \sim K R\,d$). On le calcule ici à titre de diagnostic : il est redondant avec les droites qui le produisent."""))
C.append(code(r"""def draw_lines(img, lines, color=(0, 255, 255), thickness=1, only=None):
    out = img.copy()
    for k, l in enumerate(lines.l):
        if only is not None and k not in only: continue
        a, b, c = l
        pts = []
        for x in (0, w - 1):
            if abs(b) > 1e-9: pts.append((x, -(a * x + c) / b))
        for y in (0, h - 1):
            if abs(a) > 1e-9: pts.append((-(b * y + c) / a, y))
        pts = [p for p in pts if -1 <= p[0] <= w and -1 <= p[1] <= h]
        if len(pts) >= 2:
            cv2.line(out, tuple(int(round(v)) for v in pts[0]), tuple(int(round(v)) for v in pts[1]), color, thickness, cv2.LINE_AA)
    return out

t0 = time.time(); la = hough_lines(ea, gray_a.shape, min_support=35, max_lines=40); dt = time.time() - t0
lb = hough_lines(eb, gray_b.shape, min_support=35, max_lines=40)
print(f"{len(la)} droites dans A, {len(lb)} dans B ({1000*dt:.0f} ms)")
vps = vanishing_points(la)
for v in vps:
    p = v["vp"]; print("  point de fuite :", (p[:2] / p[2]).round(0) if abs(p[2]) > 1e-6 else "à l'infini", f"({v['n_lines']} droites)")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].imshow(rgb(draw_lines(img_a, la))); ax[0].set_title("droites de A")
ax[1].imshow(rgb(draw_lines(img_b, lb))); ax[1].set_title("droites de B")
for a_ in ax: a_.axis("off")
plt.show()"""))

C.append(md(r"""## 3. 💡+🟦 Superposer les droites de A et B pour obtenir $H$ (idée 1)

Cours : si $\tilde x_B \sim H\tilde x_A$, une droite se transforme par $l_B \sim H^{-T} l_A$ ; et un point de A situé sur une droite $l_B$ de B vérifie la **contrainte d'incidence** $l_B^\top (H \tilde x_A)=0$, linéaire en $H$. On apparie les droites de A et B en prédisant $l_A \to H^{-T}l_A$, puis on résout pour $H$ par moindres carrés, en choisissant le modèle le plus simple suffisant (hiérarchie du cours : translation 2 ddl < euclidien 3 < similarité 4 < affine 6 < projectif 8).

Sans RANSAC : les mauvais appariements (arêtes de la personne, qui bouge) sont écartés par une porte de distance qui se resserre et une pondération de Tukey. ⚠️ Cette robustesse est hors cours."""))
C.append(code(r"""t0 = time.time(); rl = register_lines(gray_a, gray_b); dt_l = time.time() - t0
print(f"lignes : modèle={rl.model} ok={rl.ok} droites utilisées={rl.n_inliers}/{rl.n_matches} rms={rl.rms_error:.2f}px ({1000*dt_l:.0f} ms)")
print("rms par modèle (px) :", {k: round(v, 3) for k, v in (rl.info.get('model_rms') or {}).items()})
# droites de A transportées par H^-T, superposées à B
from types import SimpleNamespace
la_t = SimpleNamespace(l=transform_lines(rl.H, la.l))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ov = draw_lines(img_b, lb, (0, 255, 0)); ov = draw_lines(ov, la_t, (0, 0, 255))
ax[0].imshow(rgb(ov)); ax[0].set_title("B : droites de B (vert) et droites de A transportées par H (rouge)")
warped = cv2.warpPerspective(gray_b, rl.H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
ax[1].imshow(np.abs(gray_a.astype(float) - warped), cmap="gray", vmax=40); ax[1].set_title("|A - B recalé| (le décor s'éteint)")
for a_ in ax: a_.axis("off")
plt.show()"""))

C.append(md(r"""## 4. 💡 Paquets de pixels (blocs) pour obtenir $H$ (idée 2)

On découpe A en blocs de 8×8 pixels et on cherche, pour chacun, où il se superpose le mieux dans B (différence absolue moyenne, après retrait de la moyenne pour ignorer les variations d'exposition). On obtient un champ de déplacements, **sans** suivre de points ni calculer de flot. Les blocs qui ressemblent le plus à leur correspondant (peu de différence) sont ceux du décor : on en tire un premier déplacement, puis on ajuste $H$ (mêmes contraintes d'incidence que pour les droites : un point = une droite verticale + une droite horizontale).

⚠️ Recherche par pyramide (grossier → fin) et sous-pixel par parabole : hors cours."""))
C.append(code(r"""t0 = time.time(); fld = block_match(gray_a, gray_b); dt_f = time.time() - t0
t0 = time.time(); rb = register_blocks(gray_a, gray_b, field=fld); dt_b = time.time() - t0 + dt_f
print(f"blocs fiables : {fld.reliable.sum()} / {len(fld.reliable)}  -> modèle={rb.model} ok={rb.ok} rms={rb.rms_error:.2f}px ({1000*dt_b:.0f} ms)")
sel = fld.reliable
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].imshow(rgb(img_a)); q = ax[0].quiver(fld.centers[sel, 0], fld.centers[sel, 1], fld.disp[sel, 0], fld.disp[sel, 1], color="yellow", angles="xy", scale_units="xy", scale=0.25, width=0.003)
ax[0].set_title("déplacement des blocs fiables (×4)")
c = np.clip(fld.cost[sel], 0, 18)
sc_ = ax[1].scatter(fld.centers[sel, 0], fld.centers[sel, 1], c=c, cmap="viridis_r", s=18); ax[1].imshow(rgb(img_a), alpha=0.35)
ax[1].set_title("différence résiduelle par bloc (faible = décor)"); plt.colorbar(sc_, ax=ax[1], fraction=0.04)
for a_ in ax: a_.axis("off")
plt.show()"""))

C.append(md(r"""## 5. Comparaison des recalages sur cette paire

Mesure : déplacement du centre de l'image et résidu RMS interne (pas de vérité terrain sur une vraie vidéo, le banc d'essai synthétique de la section 8 fournit l'erreur réelle)."""))
C.append(code(r"""rows = []
t0 = time.time(); r_lk = register_frames(gray_a, gray_b, "lk"); rows.append(("🟧 LK + RANSAC (v1)", r_lk, time.time() - t0))
rows.append(("💡 blocs", rb, dt_b)); rows.append(("💡🟦 droites", rl, dt_l))
t0 = time.time(); r_c = register_course(gray_a, gray_b); rows.append(("💡🟦 blocs → droites", r_c, time.time() - t0))
ctr = np.array([[w / 2, h / 2]])
print(f"{'méthode':26s}{'modèle':>12s}{'décalage centre (px)':>24s}{'rms':>8s}{'temps':>9s}")
for n_, r, dt in rows:
    d = map_points(r.H, ctr)[0] - ctr[0]
    print(f"{n_:26s}{r.model:>12s}{f"({d[0]:.2f}, {d[1]:.2f})":>24s}{r.rms_error:8.2f}{1000*dt:7.0f}ms")"""))

C.append(md(r"""## 6. Masques : sans flot optique, par différence et contours (idée 3)

1. 🟦 On rééchantillonne B sur la grille de A avec $H$ ($\tilde x' = \tilde H\tilde x$). Un pixel de décor a alors la même valeur dans A et dans $B_w$ ; la différence $D=|A-B_w|$ est le **résidu** (minimum sur ±1 px, pour ne pas confondre une erreur sous-pixel avec un mouvement).
2. 💡 **Graines** : pixels où $D$ dépasse nettement son bruit (médiane + 4 MAD) et proches d'un contour de A.
3. 💡 **Objet entier** : les contours découpent l'image en cellules ; une cellule contenant assez de graines, ou entourée de contours en mouvement, est ajoutée en entier (intérieur uni d'une chemise : aucun résidu mesurable, mais le contour est bien là).
4. 🟧 Nettoyage morphologique (ouverture, fermeture, remplissage), identique à la v1.

Pourquoi pas de flot : le flot de Farneback est ~0 sur un mur uni, alors qu'un **mouvement** est mesurable aussi comme une différence après recalage."""))
C.append(code(r"""mp = MaskParams()
res = process_pair_course(gray_a, gray_b, mp, reg=r_c)
base = process_pair(gray_a, gray_b, Params())
sr = res.seeds
raw, cells = complete_with_edges(sr.seeds, sr.edges.edges, sr.valid, mp, sr.weak)

def overlay(g, m, col=(0, 0, 255)):
    o = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); s = m > 0
    o[s] = (0.5 * o[s] + 0.5 * np.array(col)).astype(np.uint8); return o

fig, ax = plt.subplots(2, 3, figsize=(15, 6.6))
ax[0, 0].imshow(np.clip(sr.D * 8, 0, 255), cmap="gray"); ax[0, 0].set_title(f"résidu D = |A - B recalé| (x8), seuil τ={sr.tau:.1f}")
ov = cv2.cvtColor(gray_a, cv2.COLOR_GRAY2BGR); ov[sr.edges.edges] = (0, 255, 0); ov[sr.seeds] = (0, 0, 255)
ax[0, 1].imshow(rgb(ov)); ax[0, 1].set_title("contours (vert) et graines (rouge)")
ax[0, 2].imshow(rgb(overlay(gray_a, cells))); ax[0, 2].set_title("cellules acceptées (objet entier)")
ax[1, 0].imshow(rgb(overlay(gray_a, res.mask))); ax[1, 0].set_title(f"masque cours + idées ({100*(res.mask>0).mean():.1f} % de l'image)")
ax[1, 1].imshow(rgb(overlay(gray_a, base.mask))); ax[1, 1].set_title(f"masque v1 : LK+RANSAC+Farneback ({100*(base.mask>0).mean():.1f} %)")
mp_h = MaskParams(hull=True); sr_h = seeds_from_difference(gray_a, gray_b, r_c.H, mp_h)
m_h = mask_from_seeds(sr_h.seeds, sr_h.edges.edges, sr_h.valid, mp_h, sr_h.weak)
ax[1, 2].imshow(rgb(overlay(gray_a, m_h))); ax[1, 2].set_title("variante « enveloppe convexe » des graines")
for a_ in ax.ravel(): a_.axis("off")
plt.tight_layout(); plt.show()
a_, b_ = res.mask > 0, base.mask > 0
print(f"IoU masque cours/idées vs v1 : {(a_ & b_).sum() / max(1, (a_ | b_).sum()):.2f}  (aucune des deux n'est la vérité)")"""))
C.append(md(r"""**Lecture.** Le masque cours + idées n'a **pas** les faux positifs de la v1 (poteau, cadre de porte : leur résidu après recalage est un liseré fin, rejeté), mais il ne retient que les parties qui bougent vraiment ici (bras, tête). Le torse est une chemise sombre devant une porte sombre : aucun contour ne le sépare du fond, donc la complétion par cellules ne peut pas l'isoler. 

La variante « enveloppe convexe » (idée « l'objet reste entier » poussée à l'extrême) remplit mieux la personne sur des données synthétiques planes (section 8) mais **dérape sur la vraie vidéo** : les liserés de parallaxe (cadre de porte, poteau) se retrouvent dans le même groupe de graines que la personne et l'enveloppe avale le mur. C'est la vraie limite du modèle plan : l'idée marche quand la scène est plane, pas quand elle a du relief."""))

C.append(md(r"""## 7. Lissage temporel (idée 3)

Hypothèse : un objet reste entier d'une frame à l'autre. On calcule les graines sur plusieurs paires consécutives, on les ramène sur la grille de la frame $t$ avec les homographies **composées** (🟦 cours : produit de matrices, $M = H_{t+k-1}\cdots H_t$, et inverse pour le passé), puis on vote (poids triangulaires, seuil 0,5). La caméra est compensée sans aucun flot ; seul le mouvement propre de l'objet (quelques pixels par pas) reste.

Les paires sont prises tous les 3 frames : à 1 frame d'écart, l'objet bouge trop peu pour que la différence dépasse le bruit."""))
C.append(code(r"""frames = [load_frame(i) for i in range(70, 101, 3)]
G = [g for _, g in frames]; I = [im for im, _ in frames]
regs = [register_pair(G[i], G[i + 1]) for i in range(len(G) - 1)]
srs = [seeds_from_difference(G[i], G[i + 1], regs[i].H, mp) for i in range(len(G) - 1)]
Hs = [r.H for r in regs]; oks = [r.ok for r in regs]
raw_m = [mask_from_seeds(s.seeds, s.edges.edges, s.valid, mp, s.weak) for s in srs]
vs = vote([s.seeds for s in srs], Hs, oks, window=2); vw = vote([s.weak for s in srs], Hs, oks, window=2)
sm_m = [mask_from_seeds(v, s.edges.edges, s.valid, mp, wk) for v, wk, s in zip(vs, vw, srs)]
area = lambda ms: np.array([(m > 0).mean() * 100 for m in ms])
print("aire du masque (%), brut   :", area(raw_m).round(1))
print("aire du masque (%), lissé  :", area(sm_m).round(1))
print(f"écart-type de l'aire : brut {area(raw_m).std():.2f}  lissé {area(sm_m).std():.2f}")
k = 3
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].imshow(rgb(I[k])); ax[0].set_title(f"frame {70+3*k}")
ax[1].imshow(rgb(overlay(G[k], raw_m[k]))); ax[1].set_title("masque brut")
ax[2].imshow(rgb(overlay(G[k], sm_m[k]))); ax[2].set_title("masque lissé (±2 paires)")
for a_ in ax: a_.axis("off")
plt.show()"""))
C.append(md(r"""**Lecture.** Sur cette séquence réelle, le vote rend l'aire du masque plus stable (écart-type 0,81 → 0,49 point d'image) et supprime des îlots isolés, mais il rétrécit aussi le masque (les parties vues sur une seule paire disparaissent) et ne comble pas un torse sans contraste. Sur le banc synthétique (section 8) l'effet sur l'IoU est même **négatif** : voter sur les graines fait passer l'IoU de ~0,46 à ~0,21 (les croissants fins d'un objet qui avance de 5 px par paire ne se recouvrent pas d'une paire à l'autre) ; voter sur les masques complétés est à peu près neutre (0,43 à 0,44). Le lissage n'est donc utile que si le mouvement entre deux paires est petit devant la taille des zones votées."""))

C.append(md(r"""## 8. Banc d'essai à vérité terrain (synthétique)

Sur une vraie vidéo on n'a pas la vérité. On fabrique donc des séquences où elle est connue : une vraie frame sert de décor, vue à travers un mouvement de caméra connu $G_t$ (translation, rotation, zoom, petit terme projectif), avec un objet mobile collé dedans (texturé ou uni), du bruit (σ=1,5) et des variations d'exposition. On en déduit la vraie $H$ et le vrai masque.

⚠️ Le monde est **plan** (une homographie l'explique exactement) : c'est le cas favorable. La parallaxe de la vraie vidéo n'y est pas ; elle est visible à la section 6."""))
C.append(code(r"""import benchmark as B
rows = B.run(seeds=(0, 1), out=ROOT / "outputs" / "benchmark.csv")
B.summarize(rows)"""))
C.append(code(r"""import collections
mm = list(dict.fromkeys(r["method"] for r in rows if r["kind"] == "mask"))
scs = list(dict.fromkeys(r["scenario"] for r in rows))
tab = np.array([[np.median([x["iou"] for x in rows if x["kind"] == "mask" and x["scenario"] == s and x["method"] == m]) for m in mm] for s in scs])
fig, ax = plt.subplots(figsize=(11, 3.6))
im = ax.imshow(tab, vmin=0, vmax=1, cmap="viridis")
ax.set_xticks(range(len(mm))); ax.set_xticklabels([m.replace(" | ", "\n") for m in mm], fontsize=7)
ax.set_yticks(range(len(scs))); ax.set_yticklabels(scs, fontsize=8)
for i in range(len(scs)):
    for j in range(len(mm)): ax.text(j, i, f"{tab[i, j]:.2f}", ha="center", va="center", color="w" if tab[i, j] < .6 else "k", fontsize=8)
ax.set_title("IoU médian du masque (1 = parfait)"); plt.colorbar(im, ax=ax, fraction=0.03); plt.tight_layout(); plt.show()"""))

C.append(md(r"""## 9. Verdict : ce que disent les chiffres

**Recalage (erreur sur la vraie $H$)**
- 💡🟦 Les **droites** (idée 1) sont les plus précises : ~0,4 à 0,8 px, contre ~1,6 px pour LK + RANSAC et 0,2 à 3,5 px pour les blocs.
- 💡 Les **blocs** (idée 2) sont excellents quand l'objet est uni (~0,2 à 0,4 px) mais se dégradent quand un objet texturé en mouvement pollue le champ (2,6 à 3,5 px) : le choix « les blocs qui diffèrent le moins » ne suffit pas à l'écarter. En combinaison (blocs → droites) on garde la précision des droites avec la portée des blocs.
- Limite commune : au-delà de ~30 px de mouvement par paire (caméra qui pivote vite, frames ≥ ~118) les blocs et les droites échouent, comme la v1.

**Masque**
- La v1 (flot de Farneback) a de meilleurs IoU quand l'objet est texturé (0,3 à 0,6), car le flot le remplit ; sur un objet **uni** elle chute (0,27) et sur un objet lent elle s'effondre (0,0).
- Le masque par différence + contours seul est plus conservateur : peu de faux positifs, mais il ne retient que les bords en mouvement (IoU 0,0 à 0,5).
- L'ajout de l'**enveloppe convexe** (« l'objet reste entier ») monte à 0,82 sur le banc synthétique, **y compris pour l'objet uni**, mais échoue sur la vraie vidéo (parallaxe, section 6). C'est donc un résultat sur le monde plan uniquement.
- Le **lissage temporel** ne gagne rien en IoU sur le banc (graines : 0,21 contre 0,46 sans vote ; masques : 0,43 à 0,44) : il ne stabilise que l'aire du masque sur la vraie séquence (écart-type 0,81 → 0,49), au prix d'un masque plus petit.

**À retenir pour le Rapport 2 (uniquement le cours)** : les droites et les blocs avec contraintes d'incidence sont défendables avec le cours ; l'estimation robuste (Tukey), Sobel/NMS/hystérésis et la recherche de blocs doivent être présentés comme des outils hors cours. Pour la scène complexe (relief), il faudra un modèle au-delà de l'homographie unique.

| Étape | 🟦 Cours | 🟧 Extérieur | 💡 Idée du projet |
|---|---|---|---|
| Contours | - | (Canny non utilisé) | Sobel + NMS + hystérésis écrits à la main |
| Droites | $l=(a,b,c)$, Hough $\rho=x\cos\theta+y\sin\theta$, $l_1\times l_2$, points de fuite | - | Hough orienté (polarité) |
| $H$ | $H^{-T}l$, hiérarchie des modèles, simplest adequate model | RANSAC (v1) | incidence $l_B^\top Hx_A=0$ ; droites ; blocs |
| Mouvement propre | $x'=Hx$ (rééchantillonnage) | flot de Farneback (v1) | différence + contours + objet entier |
| Plusieurs frames | composition de $H$ par produit matriciel | - | vote temporel compensé |"""))

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1], len(C), "cells")
