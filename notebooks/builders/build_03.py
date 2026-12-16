"""Builds notebooks/03_relief_fusion_objects.ipynb (then execute it with nbconvert)."""
import sys
import nbformat as nbf
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md

C = []
C.append(md(r"""# v3 : relief, blocs en mouvement, objets entiers

Le notebook 02 comparait la v1 (OpenCV : LK + RANSAC + Farneback) à la v2 (cours + idées : droites, blocs, différence + contours). Il restait trois défauts :
1. **le torse** : seules les parties qui bougent beaucoup (bras, tête) sont marquées ;
2. **le relief** : les structures statiques hors du plan principal (cadre de porte, poteau) ressortent comme « mobiles » ;
3. **le lissage temporel** n'apportait rien.

Ce notebook ajoute, une étape à la fois :

| # | Étape | Origine |
|---|---|---|
| 1 | contours fins : hystérésis permissive pour fermer les cellules (le contour t-shirt / porte) | 💡 Idée |
| 2 | blocs en mouvement : un bloc dont le déplacement n'est expliqué ni par $H$ ni par le relief | 💡 Idée + 🟦 Cours |
| 3 | relief : homographie induite par un plan, parallaxe, épipôle trouvé comme un point de fuite | 🟦 Dérivé du cours |
| 4 | objets entiers : instances d'un réseau de segmentation (YOLO11-seg) | 🟧 Extérieur |
| 5 | mémoire : un objet qui bougeait reste « mobile » quelques paires (nouvel usage du temporel) | 💡 Idée + 🟦 Cours |
| 6 | flot de Farneback comme indice supplémentaire (option) | 🟧 Extérieur |

Les versions v1 et v2 restent dans le code et servent de comparaison. Légende : 🟦 Cours · 🟧 Extérieur · 💡 Idée du projet · ⚠️ écrit à la main mais hors cours."""))

C.append(code(r"""import sys, time
from pathlib import Path
import cv2, numpy as np
import matplotlib.pyplot as plt

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from motion_mask import Params, process_pair
from motion_mask import segmentation as seg
from motion_mask.blocks import block_match
from motion_mask.edges import detect_edges
from motion_mask.evaluation import Scene3D, make_scene3d, mask_scores
from motion_mask.pipeline_course import process_pair_course
from motion_mask.pipeline_v3 import V3Params, process_pair_v3, register_v3, track_memory, moving_blocks
from motion_mask.relief import block_residuals, estimate_epipole, epipolar_distance
from motion_mask.mask_course import MaskParams, seeds_from_difference, mask_from_seeds

plt.rcParams["figure.dpi"] = 75
VIDEO = ROOT / "data/raw/indoor_hallway_handheld_30s.mp4"
FRAME_A, STEP, WIDTH = 70, 6, 640
print("segmentation disponible :", seg.available())

def load_frame(idx):
    cap = cv2.VideoCapture(str(VIDEO)); cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read(); assert ok
    s = WIDTH / f.shape[1]
    small = cv2.resize(f, (WIDTH, round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
def overlay(g, m, col=(0, 0, 255)):
    o = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if g.ndim == 2 else g.copy(); s = m > 0
    o[s] = (0.5 * o[s] + 0.5 * np.array(col)).astype(np.uint8); return o
def show(imgs, titles, cols=None, h=3.6):
    cols = cols or len(imgs); rows = (len(imgs) + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(4.4 * cols, h * rows), squeeze=False)
    for a_ in ax.ravel(): a_.axis("off")
    for a_, im, t in zip(ax.ravel(), imgs, titles):
        a_.imshow(rgb(im) if im.ndim == 3 else im, cmap=None if im.ndim == 3 else "gray"); a_.set_title(t, fontsize=9)
    plt.tight_layout(); plt.show()

img_a, gray_a = load_frame(FRAME_A); img_b, gray_b = load_frame(FRAME_A + STEP)
reg, field = register_v3(gray_a, gray_b)
print(f"recalage (cours) : {reg.model}, rms {reg.rms_error:.2f}px")"""))

# ---------------------------------------------------------------- 1 edges
C.append(md(r"""## 1. 💡 Contours fins : ne plus perdre le contour du t-shirt

Le gradient voit bien le bord du t-shirt contre la porte, mais il est faible (tissu sombre sur porte sombre). Les seuils d'hystérésis par défaut (25 % / 50 % du 98e centile du gradient) l'éliminent. Pour **découper les cellules** (et seulement pour ça), on utilise des seuils permissifs (6 % / 15 %) et on soude les trous de moins de 5 px. Les droites et le recalage gardent les contours par défaut, plus propres.

⚠️ Sobel / NMS / hystérésis : écrits à la main, hors cours."""))
C.append(code(r"""rng = np.random.default_rng(0)
def cells_img(edges, seal):
    e = cv2.dilate(edges.astype(np.uint8), np.ones((seal, seal), np.uint8)) > 0
    n, lab = cv2.connectedComponents((~e).astype(np.uint8), connectivity=4)
    col = rng.integers(40, 255, (n, 3)).astype(np.uint8); col[0] = 0
    return col[lab], lab

e_def = detect_edges(gray_a).edges
e_perm = detect_edges(gray_a, low=0.06, high=0.15).edges
c_def, lab_def = cells_img(e_def, 3); c_perm, lab_perm = cells_img(e_perm, 5)
pt = (300, 250)   # un point du torse
for name, lab in (("défaut", lab_def), ("permissif", lab_perm)):
    print(f"cellule qui contient le torse {pt} ({name}) : {100 * (lab == lab[pt[1], pt[0]]).mean():.1f} % de l'image")
show([cv2.cvtColor(np.where(e_def, 255, 0).astype(np.uint8), cv2.COLOR_GRAY2BGR), cv2.cvtColor(np.where(e_perm, 255, 0).astype(np.uint8), cv2.COLOR_GRAY2BGR), c_def, c_perm],
     ["contours par défaut (25 % / 50 %)", "contours permissifs (6 % / 15 %)", "cellules (défaut, soudure 3 px)", "cellules (permissif, soudure 5 px)"], cols=2)"""))
C.append(md(r"""**Lecture.** Avec les seuils par défaut, le torse appartient à la même cellule que la porte. Avec les seuils permissifs, une partie du contour t-shirt / porte réapparaît et le torse se sépare en partie. Ce n'est pas suffisant seul (le contour reste ouvert par endroits) : les cellules deviennent un indice parmi d'autres, et les objets entiers viennent de la section 4."""))

# ---------------------------------------------------------------- 2 blocks
C.append(md(r"""## 2. 💡🟦 Blocs en mouvement

Chaque bloc 8×8 fiable a un déplacement mesuré (idée 2). L'homographie du décor prédit où il devrait être : $H\tilde x$ (cours). La différence est le **résidu** du bloc. Sans relief, un bloc dont le résidu dépasse 2 px bouge par lui-même. Avec relief, on tolère un résidu le long de sa droite épipolaire (section 3). On ne garde un bloc mobile que si la différence d'image le confirme aussi (au moins 20 % de pixels « faibles » dans le bloc après la recherche de parallaxe), ce qui élimine les blocs à cheval sur un poteau fin."""))
C.append(code(r"""C, P, R = block_residuals(field, reg.H)
rn = np.linalg.norm(R, axis=1)
bm, sel = moving_blocks(field, reg.H, None, V3Params(), gray_a.shape)
print(f"{len(C)} blocs fiables, résidu médian {np.median(rn):.2f}px, {sel.sum()} au-dessus de 2 px")
img = img_a.copy()
for c, r in zip(C, R):
    col = (0, 0, 255) if np.linalg.norm(r) > 2 else (0, 255, 0)
    cv2.arrowedLine(img, tuple(int(v) for v in c), tuple(int(v) for v in c + 3 * r), col, 1, tipLength=0.3)
show([img, overlay(gray_a, bm)], ["résidus des blocs après H (×3) ; rouge > 2 px", "empreinte des blocs en mouvement"])"""))
C.append(md(r"""**Lecture.** Ici la plupart des blocs fiables sont **sur la personne** (les murs sont unis, donc peu de blocs fiables). Les blocs du tissu tiré par le bras ont un résidu de plusieurs pixels : ils apportent un indice de mouvement là où la différence d'image est faible. Conséquence pour le relief (section 3) : on ne peut pas estimer la direction de déplacement de la caméra à partir de tous les blocs, il faut d'abord écarter les objets."""))

# ---------------------------------------------------------------- 3 relief
C.append(md(r"""## 3. 🟦 Relief : homographie induite par un plan et parallaxe (dérivé du cours)

**Ce que dit le cours.** Les vues d'une surface plane sont liées par une homographie (*Scene Geometry I*, recalage : « different views of planar surface → projective »), l'**homographie induite par un plan** $H_\Pi$ (*Scene Geometry II*, lignes de fuite). Avec $\tilde x \sim K[R|t]X$ (cours) et un plan $n^\top X = d$ (incidence point-plan, cours), un point du plan passe d'une vue à l'autre par

$$H_\Pi = K\,(R + t\,n^\top / d)\,K^{-1}.$$

**Ce qu'on en déduit.** Un point statique *hors* du plan ne suit pas $H_\Pi$ : après recalage, il garde un résidu, la **parallaxe**. Tous les points statiques voient la même translation $t$, donc tous les résidus de parallaxe sont portés par des droites qui passent par un même point, l'**épipôle** $e \sim K t$ (l'image de la direction de déplacement). On le trouve exactement comme un point de fuite : intersection de nombreuses droites, $\tilde x = \tilde l_1 \times \tilde l_2$ (cours), ici les droites qui joignent $H\tilde x$ et la position mesurée (droite par deux points, $\tilde l = \tilde x_1 \times \tilde x_2$, cours). Chaque intersection de deux droites est un candidat ; celui que le plus de résidus confirment l'emporte (consensus exhaustif, pas de tirage aléatoire), puis moindres carrés pondérés (⚠️ Tukey, hors cours).

**Comment on s'en sert.** Pour chaque pixel, on cherche la meilleure correspondance dans B **le long de sa droite épipolaire** (recherche 1D). La différence qui reste n'est pas expliquée par le relief : c'est un mouvement propre.

**Limite fondamentale.** Avec deux images, un objet qui se déplace *le long* de sa droite épipolaire est indiscernable d'un point plus proche ou plus lointain.

🟧 À titre de comparaison : la matrice fondamentale d'OpenCV (RANSAC sur les suivis LK) donne aussi un épipôle, $F^\top e' = 0$ ; ce n'est pas dans le cours."""))
C.append(md(r"""### 3a. Sur une scène synthétique avec relief (vérité connue)

Décor = une vraie frame sur un plan à 4 m ; trois poteaux texturés à 1,6 m (statiques, donc parallaxe) ; une vraie personne découpée, à 2,5 m, qui se déplace verticalement ; caméra qui se translate latéralement. Chaque couche bouge par sa propre $H_\Pi$."""))
C.append(code(r"""import benchmark as B
base, tex = B.load_world()
sc = Scene3D("latéral, personne traverse", obj_speed=(0.0, 0.03))
scene = make_scene3d(base, tex, sc); k = 2
SA, SB, gt, poles = scene["frames"][k], scene["frames"][k + 1], scene["gt_masks"][k], scene["static_parallax"][k]
s_reg, s_field = register_v3(SA, SB)
insts = seg.instances(SA) if seg.available() else []
objects = np.zeros(SA.shape, bool)
for ins in insts: objects |= ins.mask
objects = cv2.dilate(objects.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
_, P, R = block_residuals(s_field, s_reg.H, exclude=objects)
ep = estimate_epipole(P, R, SA.shape)
print(f"erreur de H (fond) : {B.h_error(s_reg.H, scene['Hs_gt'][k], SA.shape)[0]:.2f}px")
print(f"épipôle estimé : {ep.e.round(4)} (vrai : {scene['epipoles'][k].round(4)}) ; erreur angulaire des droites épipolaires {B.epipole_angle_deg(ep.e, scene['epipoles'][k], SA.shape):.1f}°")
img = cv2.cvtColor(SA, cv2.COLOR_GRAY2BGR)
d = np.abs(epipolar_distance(ep.e, P, R))
for p_, r_, inl in zip(P, R, ep.inliers):
    if np.linalg.norm(r_) < 1: continue
    cv2.arrowedLine(img, tuple(int(v) for v in p_), tuple(int(v) for v in p_ + 3 * r_), (0, 255, 0) if inl else (0, 0, 255), 1, tipLength=0.3)
mp = MaskParams()
masks = {}
for name, par in (("une seule H (v2)", None), ("recherche le long des droites épipolaires", (ep.e, ep.s_max))):
    sr = seeds_from_difference(SA, SB, s_reg.H, mp, parallax=par)
    masks[name] = mask_from_seeds(sr.seeds, sr.edges.edges, sr.valid, mp, sr.weak)
for name, m in masks.items():
    print(f"{name:42s} poteaux marqués à tort : {100 * ((m > 0) & poles).sum() / poles.sum():5.1f} %   IoU {mask_scores(m, gt)['iou']:.2f}")
show([img, overlay(SA, masks['une seule H (v2)']), overlay(SA, masks['recherche le long des droites épipolaires'])],
     ["résidus des blocs hors objets (vert = vers l'épipôle)", "masque v2 : une seule H", "masque avec la recherche épipolaire"])"""))
C.append(md(r"""**Lecture.** Les résidus des poteaux sont tous horizontaux (caméra qui se translate latéralement : épipôle à l'infini, droites épipolaires parallèles) et l'épipôle est retrouvé à environ 1° près. Avec une seule $H$, les poteaux entiers sont marqués ; avec la recherche le long des droites épipolaires, ils disparaissent, et la personne (qui se déplace en travers de ces droites) reste. L'IoU reste faible ici parce que la v2 ne remplit pas la personne : c'est le rôle des sections 2 et 4."""))
C.append(md(r"""### 3b. Sur la vidéo

Sur le couloir, les structures en relief (poteau, cadres de porte) sont des **lignes sans texture** : un bloc 8×8 ne peut pas y mesurer un déplacement 2D (problème d'ouverture), et les blocs texturés sont surtout sur les personnes. L'épipôle n'est donc estimable que quand il reste assez de blocs texturés **hors des objets détectés**. La v3 ne l'utilise que si au moins 40 blocs s'accordent sur lui (150 à 200 sur les scènes synthétiques) ; en dessous, un accord de 15 ou 20 blocs peut être dû au hasard (bruit de recalage), et la v3 retombe sur une seule homographie pour cette paire."""))
C.append(code(r"""for a, st in [(70, 6), (82, 3), (100, 6), (300, 3), (450, 3), (600, 3)]:
    (ia, A), (_, Bf) = load_frame(a), load_frame(a + st)
    r_, f_ = register_v3(A, Bf)
    objs = np.zeros(A.shape, bool)
    for ins in (seg.instances(ia) if seg.available() else []): objs |= ins.mask
    objs = cv2.dilate(objs.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    _, P_, R_ = block_residuals(f_, r_.H, exclude=objs)
    e = estimate_epipole(P_, R_, A.shape, min_lines=12)
    n_long = int((np.linalg.norm(R_, axis=1) >= 1).sum())
    txt = "aucun" if e is None else f"{e.inliers.sum()} blocs d'accord -> " + ("utilisé" if e.inliers.sum() >= 40 else "rejeté (< 40)")
    print(f"paire {a}->{a + st}: {len(P_):3d} blocs fiables hors objets, {n_long:3d} avec un résidu >= 1 px | épipôle : {txt}")"""))

# ---------------------------------------------------------------- 4 instances
C.append(md(r"""## 4. 🟧 Objets entiers : instances d'un réseau de segmentation

Un réseau pré-entraîné (Ultralytics YOLO11-seg, classes COCO : personne, chaise, plante...) donne, pour chaque objet, sa zone complète, **qu'il bouge ou non**. Il ne dit pas ce qui bouge : c'est la géométrie qui le dit. Règle : une instance est retenue en entier si au moins 6 % de sa surface (et au moins 150 px) porte un indice de mouvement (graines de différence, blocs mobiles, flot en option). Une personne immobile ne porte pas d'indice et reste hors du masque.

🟧 Extérieur, pas dans le cours ; facultatif dans le code (sans `ultralytics`, la v3 tourne sans instances)."""))
C.append(code(r"""r3 = process_pair_v3(gray_a, gray_b, img_a=img_a, reg=reg, field=field)
for kk, ins in enumerate(r3.instances):
    n_ev = (ins.mask & r3.evidence).sum()
    print(f"instance {kk}: {ins.label} ({ins.score:.2f}), {ins.mask.sum()} px, indices {n_ev} px ({100 * n_ev / ins.mask.sum():.1f} %) -> {'mobile' if kk in r3.moving_instances else 'statique'}")
ev = img_a.copy(); ev[r3.block_mask] = (255, 128, 0); ev[r3.seeds.seeds] = (0, 0, 255)
ins_img = img_a.copy()
for kk, ins in enumerate(r3.instances):
    cnts, _ = cv2.findContours(ins.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ins_img, cnts, -1, (0, 0, 255) if kk in r3.moving_instances else (200, 200, 200), 2)
show([ev, ins_img, overlay(gray_a, r3.mask)], ["indices : différence (rouge), blocs (bleu)", "instances (rouge = retenue)", "masque v3"])"""))

# ---------------------------------------------------------------- 5 fusion real
C.append(md(r"""## 5. Comparaison sur la vidéo : v1, v2, v3

Même paire et autres moments de la vidéo (deux personnes, mouvements rapides). Pas de vérité terrain : à juger à l'œil. Pour les frames 450 et 600, le recalage par les blocs échoue avec la recherche par défaut (panoramique rapide) ; la v3 relance avec un niveau de pyramide de plus (±96 px)."""))
C.append(code(r"""imgs, titles = [], []
for a, st in [(70, 6), (94, 3), (300, 3), (450, 3), (600, 3)]:
    (ia, A), (_, Bf) = load_frame(a), load_frame(a + st)
    v1 = process_pair(A, Bf, Params()).mask
    rv3 = process_pair_v3(A, Bf, img_a=ia)
    v2 = process_pair_course(A, Bf, reg=rv3.reg).mask
    v3n = process_pair_v3(A, Bf, V3Params(instances=False), reg=rv3.reg).mask
    for m, t in ((v1, "v1"), (v2, "v2"), (v3n, "v3 sans instances"), (rv3.mask, "v3 complet")):
        imgs.append(overlay(A, m)); titles.append(f"{a}->{a + st} {t} ({100 * (m > 0).mean():.1f} %)")
show(imgs, titles, cols=4, h=2.6)"""))
C.append(md(r"""**Lecture.** La v1 déborde (halos du flot, poteau), la v2 ne garde que des morceaux, la v3 sans instances ajoute les blocs et les cellules mais reste partielle, la v3 complète prend en entier les personnes qui portent des indices de mouvement (à 450, la personne de gauche n'en porte pas assez et reste hors du masque, alors que la v1 la marque en partie). Les risques de la v3 complète, visibles ici : quand le recalage échoue, tout objet détecté reçoit des indices et est retenu ; et une instance mal segmentée (bras coupé, deux personnes fusionnées) se retrouve telle quelle dans le masque."""))

# ---------------------------------------------------------------- 6 memory
C.append(md(r"""## 6. 💡🟦 Mémoire : le temporel, utilisé là où il sert

Le vote temporel du notebook 02 lissait des graines fines qui ne se recouvrent pas d'une paire à l'autre. On le réutilise **au niveau des objets** : une instance retenue « mobile » à la paire $t-k$ (k ≤ 3) reste mobile à la paire $t$ si, ramenée sur la frame $t$ par les homographies composées (🟦 produit de matrices), elle recouvre (IoU ≥ 0,3) une instance de la frame $t$, même si ses indices de mouvement ont chuté (personne qui ralentit, mouvement le long d'une droite épipolaire). Un objet resté immobile depuis plus de 3 paires sort du masque."""))
C.append(code(r"""seq = [load_frame(i) for i in range(60, 331, 3)]
res = [process_pair_v3(seq[i][1], seq[i + 1][1], img_a=seq[i][0]) for i in range(len(seq) - 1)]
mem = track_memory(res, memory=3)
area = lambda ms: np.array([(m > 0).mean() * 100 for m in ms])
a0, a1 = area([r.mask for r in res]), area(mem)
n_on = lambda r: len(r.moving_instances)
print(f"{len(res)} paires (frames 60 à 330, pas de 3)")
print(f"paires où la mémoire ajoute un objet : {int((a1 > a0 + 0.1).sum())}")
print(f"écart-type de l'aire d'une paire à la suivante : sans mémoire {np.abs(np.diff(a0)).mean():.2f} pt, avec {np.abs(np.diff(a1)).mean():.2f} pt")
fig, ax = plt.subplots(figsize=(11, 2.8))
x = np.arange(60, 60 + 3 * len(res), 3)
ax.plot(x, a0, label="v3 sans mémoire"); ax.plot(x, a1, label="v3 + mémoire (3 paires)", linestyle="--")
ax.set_xlabel("frame"); ax.set_ylabel("aire du masque (%)"); ax.legend(); plt.tight_layout(); plt.show()
k = int(np.argmax(a1 - a0))
show([overlay(seq[k][1], res[k].mask), overlay(seq[k][1], mem[k])], [f"frame {x[k]} sans mémoire", f"frame {x[k]} avec mémoire"])"""))

# ---------------------------------------------------------------- 7 benchmark
C.append(md(r"""## 7. Banc d'essai avec relief (vérité terrain synthétique)

Cinq scènes à couches (plans à 4 m / 1,6 m / 2,5 m), vraie personne découpée, deux tirages chacune ; un vrai personnage **statique** est aussi présent dans le décor (il ne doit pas être marqué). Colonnes : les scènes, dans l'ordre : latéral avec personne qui traverse les droites épipolaires ; latéral avec personne qui se déplace le long des droites (cas dégénéré) ; caméra qui avance ; rotation pure (pas de parallaxe) ; personne lente."""))
C.append(code(r"""rows3 = B.run3d(seeds=(0, 1), out=ROOT / "outputs" / "benchmark3d.csv")
B.summarize3d(rows3)"""))
C.append(code(r"""mm = list(dict.fromkeys(r["method"] for r in rows3 if r["kind"] == "mask"))
scs = list(dict.fromkeys(r["scenario"] for r in rows3))
tab = np.array([[np.median([x["iou"] for x in rows3 if x["kind"] == "mask" and x["scenario"] == s and x["method"] == m]) for m in mm] for s in scs])
fig, ax = plt.subplots(figsize=(12, 3.4))
im = ax.imshow(tab, vmin=0, vmax=1, cmap="viridis")
ax.set_xticks(range(len(mm))); ax.set_xticklabels(mm, fontsize=7, rotation=20, ha="right")
ax.set_yticks(range(len(scs))); ax.set_yticklabels(scs, fontsize=8)
for i in range(len(scs)):
    for j in range(len(mm)): ax.text(j, i, f"{tab[i, j]:.2f}", ha="center", va="center", color="w" if tab[i, j] < .6 else "k", fontsize=8)
ax.set_title("IoU médian du masque (1 = parfait)"); plt.colorbar(im, ax=ax, fraction=0.03); plt.tight_layout(); plt.show()"""))

C.append(md(r"""## 8. Verdict

**Ce que disent les chiffres (banc d'essai avec relief, section 7)**

- **Recalage** : la chaîne du cours (blocs → droites, avec relance si le mouvement est grand) reste précise en présence de relief, 0,26 à 0,33 px d'erreur sur la $H$ du fond (0,98 px en rotation pure), contre 1,0 à 7,0 px pour LK + RANSAC, que les poteaux et la personne attirent.
- **Épipôle** : trouvé comme un point de fuite (intersection des droites de résidu), il est à 1,0 à 2,6° près ; la matrice fondamentale d'OpenCV donne 4,8 à 10,1°.
- **Relief** : la part des poteaux statiques marqués à tort tombe de 67 à 95 % (v2) à 2 à 8 % (v3). Sans la recherche épipolaire (« v3 sans relief »), elle remonte à 74 à 89 %.
- **Masque** : la v3 complète atteint un IoU de 0,70 / 0,81 / 0,84 / 0,60 (latéral, avant, rotation pure, personne lente), contre 0,15 / 0,24 / 0,61 / 0,00 pour la v1 et 0,08 à 0,29 pour la v2.
- **Les blocs mobiles sont un compromis** : sans eux, l'IoU monte à 0,84 à 0,88 sur trois scènes (moins de faux positifs au bord des poteaux), mais tombe à 0,00 sur la personne lente, que seuls les blocs détectent. Je les garde activés.
- **Les instances font l'essentiel du remplissage** : sans elles, l'IoU retombe à 0,00 à 0,29. La géométrie dit *ce qui bouge*, la segmentation dit *où s'arrête l'objet*.
- **Mémoire** : neutre quand le mouvement est net, utile quand l'indice faiblit (personne lente : 0,60 → 0,74). Sur la vidéo (frames 60 à 330), elle ajoute un objet dans 17 paires sur 90 et réduit le saut moyen d'aire d'une paire à la suivante de 3,16 à 2,08 points.
- **Cas dégénéré** (personne qui se déplace le long des droites épipolaires) : la v3 ne voit rien (0,00), c'est la limite à deux images annoncée en section 3. Le flot de Farneback en option rattrape une partie (0,52), mais par sa composante transverse bruitée, pas par un principe géométrique.

**Sur la vidéo du couloir**

- La v3 prend les personnes en entier (torse compris) et ignore une personne détectée sans indice de mouvement.
- La compensation du relief **ne s'active pas** sur les paires testées : 18 à 23 blocs seulement s'accordent sur un épipôle (seuil : 40). Les structures en relief du couloir sont des lignes sans texture (poteau, cadres) : elles ne donnent pas de déplacement 2D mesurable. Des liserés de parallaxe restent donc visibles par moments (cadre de porte, frames 180 et 600).
- Risques connus : quand le recalage échoue, tout objet détecté reçoit des indices ; une instance mal segmentée passe telle quelle dans le masque.

**Pour le Rapport 2 (cours uniquement)**

| Élément | Statut |
|---|---|
| $H_\Pi = K(R + t n^\top/d)K^{-1}$, parallaxe, épipôle $e \sim Kt$ | 🟦 dérivé du cours ($\tilde x \sim K[R\|t]X$, incidence point-plan, $H_\Pi$) |
| épipôle = intersection des droites de résidu ($\tilde l = \tilde x_1 \times \tilde x_2$, $\tilde x = \tilde l_1 \times \tilde l_2$) | 🟦 cours (même calcul qu'un point de fuite) |
| recherche le long des droites épipolaires, blocs mobiles, cellules permissives, mémoire par $H$ composées | 💡 idées du projet, sur des outils du cours |
| pondération de Tukey, Sobel / NMS / hystérésis | ⚠️ écrits à la main, hors cours |
| segmentation YOLO11-seg, matrice fondamentale, flot de Farneback | 🟧 extérieur, à présenter comme comparaison ou à retirer |

Pour un rapport strictement « cours », la v3 **sans instances** est la version défendable ; elle détecte le mouvement et le relief, mais ne remplit pas les objets."""))

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1], len(C), "cells")
