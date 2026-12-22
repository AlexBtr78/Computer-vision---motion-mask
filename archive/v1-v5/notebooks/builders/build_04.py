"""Builds notebooks/04_v4_finale.ipynb (then execute it with nbconvert)."""
import sys
import nbformat as nbf
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md

C = []
C.append(md(r"""# V4 finale : le parcours complet, les choix, le code, les résultats

Ce notebook est la synthèse du projet « masque de mouvement avec une caméra qui bouge ». Il se lit seul : il rappelle le problème, déroule la chaîne V4 étape par étape (avec le code réellement exécuté), explique **pourquoi chaque choix** et **ce qui a été essayé puis rejeté**, et mesure tout sur deux vérités terrain.

**Légende des origines**, utilisée partout :
🟦 **Cours** (*Scene Geometry I / II*) · 💡 **Idée du projet** (proposée en séance, construite sur les outils du cours) · ⚠️ **Écrit à la main, hors cours** (statistique robuste, détection de contours) · 🟧 **Extérieur** (OpenCV, réseau de segmentation).

**Plan**
1. Le problème et la géométrie qui le résout
2. Le parcours v1 → v4 en un tableau
3. Les deux vérités terrain
4. La chaîne V4, étape par étape (concept, choix, code, figure)
5. Ce qui a été essayé et rejeté (chiffres reproduits ici)
6. Résultats
7. Limites, et ce qui est défendable dans le Rapport 2"""))

C.append(code(r"""import sys, inspect, time
from pathlib import Path
import cv2, numpy as np
import matplotlib.pyplot as plt
from IPython.display import Code, display, Markdown

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from motion_mask import segmentation as seg
from motion_mask.edges import detect_edges
from motion_mask.lines import hough_lines, transform_lines
from motion_mask.blocks import block_match
from motion_mask.registration_course import register_course
from motion_mask.mask_course import MaskParams, seeds_from_difference
from motion_mask.relief import block_residuals, estimate_epipole, epipolar_distance, static_line_band
from motion_mask.pipeline_v3 import V3Params, process_pair_v3, register_v3, track_memory, moving_blocks
from motion_mask.pipeline_v4 import V4Params, preset, process_pair_v4, _v4_v3, MOVABLE
from motion_mask.evaluation import load_real_gt, real_scores, Scene3D, make_scene3d, mask_scores
import eval_real as E

plt.rcParams["figure.dpi"] = 75
rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
def overlay(img, m, col=(0, 0, 255), a=0.5):
    o = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy(); s = m > 0
    o[s] = ((1 - a) * o[s] + a * np.array(col)).astype(np.uint8); return o
def show(imgs, titles, cols=None, h=3.4):
    cols = cols or len(imgs); rows = (len(imgs) + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(4.6 * cols, h * rows), squeeze=False)
    for a_ in ax.ravel(): a_.axis("off")
    for a_, im, t in zip(ax.ravel(), imgs, titles):
        a_.imshow(rgb(im) if im.ndim == 3 else im, cmap=None if im.ndim == 3 else "gray"); a_.set_title(t, fontsize=9)
    plt.tight_layout(); plt.show()
def source(f):
    display(Code(inspect.getsource(f), language="python"))

frames = E.Frames()
FRAME, STEP = 340, 3
img_a, gray_a = frames(FRAME); img_b, gray_b = frames(FRAME + STEP)
print("segmentation disponible :", seg.available())"""))

# ---------------------------------------------------------------- 1
C.append(md(r"""## 1. Le problème et la géométrie qui le résout

On veut, pour chaque image d'une vidéo filmée à la main, un **masque binaire** : blanc là où quelque chose bouge *par lui-même*, noir ailleurs. La difficulté : la caméra bouge aussi, donc **tout** bouge dans l'image.

La chaîne repose sur trois résultats du cours :

1. 🟦 **Recalage par une transformation 2D** (*Scene Geometry I*). Deux vues d'une surface plane sont liées par une homographie $\tilde x' \sim H\tilde x$. On choisit « le modèle le plus simple adéquat » dans la hiérarchie translation (2 ddl) < euclidien (3) < similarité (4) < affine (6) < projectif (8). Après recalage, le décor plan est immobile ; ce qui reste a bougé.
2. 🟦 **Relief** (*Scene Geometry II*, $\tilde x \sim K[R|t]X$, homographie induite par un plan $H_\Pi$). Un point immobile hors du plan principal garde après recalage un petit déplacement, la **parallaxe**, toujours dirigé vers un même point, l'**épipôle** $e \sim Kt$. Il se calcule exactement comme un point de fuite : intersection de droites, $\tilde x = \tilde l_1 \times \tilde l_2$.
3. 🟦 **Droites** $\tilde l = (a,b,c)$, transformée de Hough, et transport des droites par $\tilde l' \sim H^{-\top}\tilde l$ : elles servent au recalage et à reconnaître les structures droites immobiles (cadres, poteaux).

Ce que la géométrie ne sait pas faire seule : dire **où s'arrête un objet** qui ne bouge qu'en partie (un torse uni quand seul le bras bouge). C'est le rôle de la segmentation (🟧), en option."""))

# ---------------------------------------------------------------- 2
C.append(md(r"""## 2. Le parcours v1 → v4

| Version | Idée | Ce qu'elle a apporté | Ce qui restait faux |
|---|---|---|---|
| **v1** (notebook 01) | 🟧 coins + Lucas-Kanade, RANSAC, flot de Farneback après recalage | une première chaîne complète | flot nul sur les murs unis, halos, cadres de porte marqués, intérieur des vêtements vides |
| **v2** (notebook 02) | 💡 idées 1-2-3 : contours → droites → $H$, blocs → $H$, différence + contours, lissage temporel ; **sans RANSAC ni flot** | recalage le plus précis (droites), presque aucun faux positif | ne garde que les bords qui bougent ; le lissage temporel et l'enveloppe convexe ne marchent pas sur la vraie vidéo |
| **v3** (notebook 03) | 🟦 relief (épipôle, recherche le long des droites épipolaires), 💡 blocs mobiles, cellules permissives, 🟧 instances, 💡 mémoire | les personnes entières ; les poteaux en relief ne sont plus marqués (synthétique) | sur la vraie vidéo, l'épipôle n'est presque jamais mesurable : personnes immobiles, plantes et cadres marqués |
| **v4** (ce notebook) | droites rigides, épipôle de repli sur tous les blocs, garde de recalage, classes mobiles | sur la vraie vidéo : IoU 0,75 → 0,84, faux positifs 6,2 % → 3,1 % ; robuste sur toutes les scènes synthétiques | mouvement le long des droites épipolaires (limite à deux images) ; dépend du réseau pour remplir les objets |

Les sections 3 à 6 justifient chaque ligne de ce tableau par des mesures."""))

# ---------------------------------------------------------------- 3
C.append(md(r"""## 3. Deux vérités terrain

**Synthétique avec relief** (`evaluation.make_scene3d`, construit avec la formule du cours $H_\Pi = K(R + t n^\top/d)K^{-1}$) : une vraie image du couloir sur un plan à 4 m, des poteaux texturés à 1,6 m (immobiles, donc en parallaxe), une vraie personne découpée à 2,5 m qui bouge. Cinq scènes : translation latérale avec la personne qui traverse les droites épipolaires, la même avec la personne qui se déplace **le long** de ces droites (cas dégénéré), caméra qui avance, rotation pure, personne lente. Avantage : vérité exacte. Limite : monde en couches planes.

**Réelle** (`data/annotations/hallway`) : 18 frames de la vidéo, annotées pour ce notebook. Pour chaque frame, j'ai regardé t−6, t, t+6 et classé chaque personne : en mouvement, immobile ou ambiguë (exclue). Les contours viennent de SAM 2.1 à partir des boîtes, vérifiés à l'œil. On mesure l'**IoU** sur les frames où quelqu'un bouge, et la part des pixels **immobiles** marqués à tort (sur toutes les frames, y compris celles où personne ne bouge : 380 et 420).

⚠️ Ces contours viennent d'un réseau de segmentation : une méthode qui en utilise un est avantagée sur la forme exacte des bords. Une bande de 2 px autour des bords est donc ignorée."""))
C.append(code(r"""gt = load_real_gt()
ims, tit = [], []
for t in (76, 220, 340, 380, 460, 660):
    g = gt[t]; im = frames(t)[0].copy()
    im = overlay(im, g == 1, (0, 0, 255)); im = overlay(im, g == 2, (255, 255, 0))
    ims.append(im); tit.append(f"frame {t} : rouge = en mouvement, cyan = ignoré")
show(ims, tit, cols=3, h=2.8)
print(f"{len(gt)} frames annotées ; {sum((g == 1).any() for g in gt.values())} avec au moins une personne en mouvement")"""))

# ---------------------------------------------------------------- 4
C.append(md(r"""## 4. La chaîne V4, étape par étape

Exemple : la paire 340 → 343. La personne de gauche bouge (elle se retourne), celle de droite est immobile mais **devant** le mur, donc en parallaxe : c'est exactement le cas que la v3 ratait."""))
C.append(code(r"""show([img_a, img_b], [f"A = frame {FRAME}", f"B = frame {FRAME + STEP}"])"""))

C.append(md(r"""### 4.1 Résolution de travail : 640 px de large
La vidéo est en 1280×720. Tout est calculé en 640×360, puis le masque est remis à la taille d'origine. **Pourquoi** : ×4 plus rapide, et les mouvements entre deux images (3 à 40 px) restent dans la portée de la recherche par blocs. **Essayé** : la pleine résolution double les déplacements et fait sortir les panoramiques rapides de la portée de recherche."""))

C.append(md(r"""### 4.2 ⚠️ Contours : Sobel, suppression des non-maxima, hystérésis
Le gradient (Sobel) donne la force et la direction des transitions ; on garde les crêtes (NMS) et on relie avec deux seuils (hystérésis). **Deux jeux de seuils** : stricts (25 % / 50 % du 98e centile) pour les droites et le recalage, permissifs (6 % / 15 %) pour découper les cellules (le bord t-shirt / porte, faible, est perdu avec les seuils stricts). **Pourquoi pas `cv2.Canny`** : même principe, mais l'écrire montre chaque étape et donne la direction du gradient, réutilisée par le Hough orienté."""))
C.append(code(r"""source(detect_edges)
e_strict, e_perm = detect_edges(gray_a), detect_edges(gray_a, low=0.06, high=0.15)
show([np.where(e_strict.edges, 255, 0).astype(np.uint8), np.where(e_perm.edges, 255, 0).astype(np.uint8)],
     [f"stricts : {e_strict.edges.sum()} px", f"permissifs : {e_perm.edges.sum()} px"])"""))

C.append(md(r"""### 4.3 🟦 Droites (transformée de Hough orientée)
Chaque pixel de contour vote pour les droites $\rho = x\cos\theta + y\sin\theta$ compatibles avec **sa** direction de gradient (💡 vote orienté : on sait de quel côté est le clair, ce qui évite d'apparier une droite avec son opposée). Les pics sont affinés par moindres carrés. Résultat : $\tilde l = (a, b, c)$ avec $a^2 + b^2 = 1$."""))
C.append(code(r"""la = hough_lines(e_strict, gray_a.shape)
img = img_a.copy()
for l, P in zip(la.l, la.pts):
    proj = P @ np.array([-l[1], l[0]])          # position along the line direction
    p0, p1 = P[np.argmin(proj)], P[np.argmax(proj)]
    cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (0, 255, 255), 2)
show([img], [f"{len(la)} droites (segments de leurs points d'appui)"], h=4)"""))

C.append(md(r"""### 4.4 💡 Blocs : superposer des paquets de pixels (idée 2)
L'image A est découpée en blocs 8×8 ; chacun est cherché dans B (somme des différences absolues après retrait de la moyenne, pour ignorer l'exposition automatique), du grossier au fin sur une pyramide à 3 niveaux (±32 px), puis à la sous-précision par une parabole. Un bloc est **fiable** s'il est texturé dans les deux directions (plus petite valeur propre du tenseur de structure) : sur un mur uni, la position est indéterminée (problème d'ouverture). **Essayé** : Lucas-Kanade + RANSAC (v1) ; les blocs sont aussi précis et n'ont pas besoin de tirages aléatoires. Si le recalage échoue (panoramique > 32 px), la v4 relance avec un niveau de plus (±96 px)."""))
C.append(code(r"""reg, field = register_v3(gray_a, gray_b)
rel = field.reliable
img = img_a.copy()
for c, d in zip(field.centers[rel], field.disp[rel]):
    cv2.arrowedLine(img, tuple(int(v) for v in c), tuple(int(v) for v in c + 3 * d), (0, 255, 0), 1, tipLength=0.3)
show([img], [f"{rel.sum()} blocs fiables sur {len(rel)} : déplacement ×3"], h=4)
print("pourquoi si peu ?", f"{100 * rel.mean():.1f} % des blocs sont texturés : murs et portes sont unis")"""))

C.append(md(r"""### 4.5 🟦 Recalage : blocs puis droites, hiérarchie des modèles, sans RANSAC
Chaque correspondance devient une **contrainte d'incidence** linéaire en $H$ : un point de A doit tomber sur une droite de B, $\tilde l_B^\top(H\tilde x_A) = 0$. Une droite appariée donne plusieurs points ; un bloc donne deux droites (verticale et horizontale passant par sa position dans B). Les blocs donnent une première $H$, les droites l'affinent (plus précises sur ce décor).

Robustesse sans RANSAC (⚠️ hors cours) : on part d'une porte de distance large qui se resserre, et on repondère par la fonction de Tukey (les correspondances sur une personne qui bouge reçoivent un poids nul). Les cinq modèles sont ajustés et on garde **le plus simple dont l'erreur dépasse la meilleure de moins de 0,12 px** (« simplest adequate model »).

**Essayé et rejeté (v4)** : interdire aux droites de choisir un modèle plus simple que les blocs. Cela répare la rotation pure, mais les blocs se laissent entraîner par la personne et les poteaux : IoU synthétique 0,79 → 0,36 (section 5)."""))
C.append(code(r"""source(register_v3)
print(f"modèle retenu : {reg.model}, {reg.n_inliers}/{reg.n_matches} correspondances gardées, erreur rms {reg.rms_error:.2f} px")
print("erreur par modèle (px) :", {k: round(v, 3) for k, v in (reg.info.get("model_rms") or {}).items()})"""))

C.append(md(r"""### 4.6 🟦💡 Différence après recalage : les graines
On ré-échantillonne B sur la grille de A ($\tilde x' = H\tilde x$). Un pixel de décor plan a alors la même valeur dans A et $B_w$ ; la différence $D = |A - B_w|$ (minimum sur ±1 px, pour pardonner une erreur sous-pixel) est le **résidu**. Les **graines** sont les pixels où $D$ dépasse son propre niveau de bruit (médiane + 4 écarts robustes) et qui sont proches d'un contour (une zone unie ne porte pas de différence mesurable). **Pourquoi pas le flot optique** (v1) : sur un mur uni il vaut 0, et une différence est mesurable partout où il y a du contraste."""))

C.append(md(r"""### 4.7 🟦 Relief : épipôle, recherche épipolaire, droites rigides
Trois outils, du plus général au plus ciblé :

1. **Épipôle**. Après recalage, le résidu de chaque bloc immobile est porté par une droite qui passe par l'épipôle. Chaque paire de droites de résidu donne un candidat ($\tilde l_1 \times \tilde l_2$) ; celui sur lequel le plus de blocs s'accordent l'emporte (consensus exhaustif, pas de tirage), puis moindres carrés pondérés.
   * **v3** : uniquement sur les blocs hors objets détectés. Sur ce couloir, il n'y en a presque jamais assez (murs unis) : l'épipôle manquait sur presque toutes les paires.
   * **v4** : d'abord hors objets, et **en repli seulement**, sur tous les blocs. Les objets immobiles (une personne debout, une plante) s'accordent avec le décor et les objets en mouvement sont mis en minorité. Le repli n'est accepté que si au moins 10 blocs du décor, avec une vraie parallaxe (≥ 2 px), le confirment.
2. **Recherche le long des droites épipolaires**. Pour chaque pixel, on cherche la meilleure correspondance dans B *le long de sa droite épipolaire*. La différence qui reste n'est pas expliquée par le relief.
3. **Droites rigides** (v4, 🟦 droites et $H^{-\top}$). Un cadre de porte ou un poteau est une ligne **sans texture** : aucun bloc n'y mesure un déplacement 2D, donc l'épipôle ne l'aide pas. Mais une longue droite de A (≥ 90 px) qui réapparaît dans B parallèle, de même polarité, simplement décalée selon sa normale, est une structure droite immobile hors du plan : ses pixels sont déclarés immobiles là où ce décalage explique l'image."""))
C.append(code(r"""source(static_line_band)
r4 = process_pair_v4(gray_a, gray_b, preset("v4"), img_a=img_a)
e = r4.epipole
print("épipôle :", "aucun" if e is None else f"{int(e.inliers.sum())} blocs d'accord, " + ("fini en " + str(e.xy().round(0)) if e.finite else "à l'infini (translation parallèle à l'image)"))
print(f"droites rigides trouvées : {len(r4.extra['lines_found'])}, décalages (px) : {[round(d, 1) for _, d in r4.extra['lines_found']]}")
r3 = process_pair_v3(gray_a, gray_b, V3Params(), img_a=img_a)
show([overlay(img_a, r3.seeds.seeds), overlay(img_a, r4.seeds.seeds), overlay(img_a, r4.extra["static_lines"], (0, 255, 0))],
     ["graines v3 (pas d'épipôle)", "graines v4 (recherche épipolaire)", "pixels expliqués par une droite rigide"])"""))

C.append(md(r"""### 4.8 💡 Blocs mobiles
Un bloc fiable dont le résidu **sort de sa droite épipolaire** (ou, sans épipôle, dépasse 2 px) bouge par lui-même, à condition que la différence d'image le confirme (un bloc à cheval sur un poteau fin n'est pas mobile). Seuls ces blocs détectent une personne lente sur le banc synthétique (IoU 0,00 sans eux)."""))
C.append(code(r"""show([overlay(img_a, r4.block_mask, (255, 128, 0)), overlay(overlay(img_a, r4.cells, (0, 160, 255)), r4.evidence)],
     ["blocs mobiles", "indices (rouge) et cellules (orange)"])"""))

C.append(md(r"""### 4.9 💡 Cellules fermées par les contours (idée 3)
Les contours permissifs découpent l'image en cellules ; une cellule qui contient beaucoup de graines est ajoutée en entier. **Essayé et rejeté** (v2-v3) : accepter aussi les cellules « entourées » de graines, et étendre de proche en proche avec des indices faibles. Ces deux règles acceptent des battants de porte entiers bordés de liserés de parallaxe."""))

C.append(md(r"""### 4.10 🟧 Objets entiers : instances, classes mobiles, garde
Un réseau pré-entraîné (YOLO11n-seg, COCO) donne la zone de chaque objet, qu'il bouge ou non. Une instance est retenue **en entier** si au moins 6 % de sa surface (et 150 px) porte un indice de mouvement. Trois règles v4 :
* **classes mobiles uniquement** (personnes, animaux, véhicules, objets portés) : une plante texturée et floue produit de la différence d'image sans bouger ;
* **garde** : si le recalage de la paire a échoué, aucune instance n'est retenue sur ses indices (tout serait « mobile ») ; la mémoire prend le relais ;
* **essayé et rejeté** : mesurer les indices quelques pixels à l'intérieur de l'instance (perd les personnes coupées par le bord de l'image) ; décider par les seuls blocs de l'objet (aucun gain)."""))
C.append(code(r"""source(process_pair_v4)
for k, ins in enumerate(r4.instances):
    n = (ins.mask & r4.evidence).sum()
    print(f"instance {k} : {ins.label} ({ins.score:.2f}), indices sur {100 * n / ins.mask.sum():.1f} % -> {'retenue' if k in r4.moving_instances else 'non retenue'}")
show([overlay(img_a, r3.mask), overlay(img_a, r4.mask)], ["masque v3", "masque v4"])
g = gt[FRAME]
print("v3 :", {k: round(v, 2) for k, v in real_scores(r3.mask, g).items()})
print("v4 :", {k: round(v, 2) for k, v in real_scores(r4.mask, g).items()})"""))

C.append(md(r"""### 4.11 💡🟦 Mémoire
Une instance retenue à l'une des 3 paires précédentes reste « mobile » si, ramenée sur l'image courante par les homographies **composées** (🟦 produit de matrices), elle recouvre une instance de l'image courante (IoU ≥ 0,3). Elle comble les moments où une personne ralentit. C'est le seul usage du temporel qui a résisté aux mesures : le vote pixel à pixel de la v2 faisait baisser l'IoU de 0,46 à 0,21."""))
C.append(code(r"""source(track_memory)"""))

# ---------------------------------------------------------------- 5
C.append(md(r"""## 5. Ce qui a été essayé et rejeté (chiffres reproduits ici)

Chaque ligne est recalculée sur les 18 frames réelles (paires à 3 images d'écart, mémoire de 3 paires). En dernière colonne, une scène synthétique **en rotation pure**, qui piège une des variantes."""))
C.append(code(r"""from motion_mask.pipeline_v4 import register_v4
variants = {
    "v3 (point de départ)":                   ("v3", V3Params()),
    "+ droites rigides":                       ("v4", V4Params(guard=False, v3=V3Params())),
    "+ érosion des instances (rejeté)":        ("v4", V4Params(guard=False, v3=V3Params(inst_erode_px=4))),
    "+ épipôle toujours sur tous les blocs":   ("v4", V4Params(v3=V3Params(epi_exclude_objects=False, epi_always_all=True))),
    "+ épipôle de repli (décor d'abord)":      ("v4", V4Params(v3=V3Params(epi_exclude_objects=False))),
    "+ vote par blocs de l'objet (rejeté)":    ("v4", V4Params(v3=V3Params(epi_exclude_objects=False, inst_block_vote=True, inst_block_frac=0.3))),
    "+ classes mobiles = V4":                  ("v4", preset("v4")),
}
t0 = time.time()
abl = E.evaluate(list(variants), custom=variants, out=ROOT / "outputs" / "eval_real_ablation.csv", verbose=False)

import benchmark as B
base, tex = B.load_world()
rot = make_scene3d(base, tex, Scene3D(**{**B.SCENES3D[3].__dict__, "seed": 1}))
def rot_iou(kind, p):
    fr = rot["frames"]
    res = [(process_pair_v3(fr[i], fr[i + 1], p) if kind == "v3" else process_pair_v4(fr[i], fr[i + 1], p)) for i in range(len(fr) - 1)]
    return np.median([mask_scores(m, g)["iou"] for m, g in zip(track_memory(res, 3), rot["gt_masks"])])

print(f"{'variante':42s}{'IoU réel':>9s}{'faux pos. %':>12s}{'IoU rotation':>14s}")
for name, (kind, p) in variants.items():
    rr = [r for r in abl if r["method"] == name]
    print(f"{name:42s}{np.nanmean([r['iou'] for r in rr]):9.2f}{np.nanmean([r['fp_static'] for r in rr]):12.2f}{rot_iou(kind, p):14.2f}")
print(f"({time.time() - t0:.0f} s)")"""))
C.append(md(r"""**Lecture.**
* Les **droites rigides** retirent une partie des cadres et des poteaux.
* **Éroder les instances** fait perdre les personnes coupées par le bord de l'image (frames 140, 540, 840).
* L'**épipôle sur tous les blocs** est le gain principal sur la vidéo réelle (IoU 0,77 → 0,80, faux positifs 5,7 → 4,3 %) : les personnes immobiles devant le mur ne sont plus marquées (frame 420 : 15 % de faux positifs → 0 %). Utilisé **toujours**, il casse la rotation pure (IoU 0,86 → 0,00) : sans parallaxe réelle, le consensus se forme sur le mouvement rigide de la personne, qui est alors « expliqué » comme du relief. D'où la version **de repli** : le décor d'abord, tous les blocs seulement s'il ne suffit pas. Elle coûte un peu sur la vidéo réelle (0,80 → 0,78) mais tient sur toutes les scènes (rotation 0,92) : je préfère une règle qui ne casse nulle part.
* Le **vote par blocs** de l'objet n'apporte rien.
* Les **classes mobiles** retirent la plante de la frame 780 et la majorité des faux positifs restants.

Autres essais, déjà chiffrés dans les notebooks 02 et 03 : enveloppe convexe des graines (IoU 0,82 sur le banc plan, mais avale le mur sur la vraie vidéo) ; vote temporel des graines (IoU 0,46 → 0,21) ; flot de Farneback en indice supplémentaire (moins précis) ; matrice fondamentale d'OpenCV pour l'épipôle (4,8 à 10° d'erreur, contre 1 à 2,6° pour le consensus)."""))

# ---------------------------------------------------------------- 6
C.append(md(r"""## 6. Résultats

### 6.1 Vidéo réelle (18 frames annotées)"""))
C.append(code(r"""rows = E.evaluate(["v1", "v2", "v3", "v4", "v4-cours"], out=ROOT / "outputs" / "eval_real.csv", verbose=False)
E.summarize(rows)
ts = sorted({r["frame"] for r in rows})
fig, ax = plt.subplots(1, 2, figsize=(14, 3.4))
for m in ["v1", "v3", "v4", "v4-cours"]:
    ax[0].plot(ts, [next(r["iou"] for r in rows if r["method"] == m and r["frame"] == t) for t in ts], "o-", label=m)
    ax[1].plot(ts, [next(r["fp_static"] for r in rows if r["method"] == m and r["frame"] == t) for t in ts], "o-", label=m)
ax[0].set_title("IoU par frame (trous = personne ne bouge)"); ax[1].set_title("faux positifs (% des pixels immobiles)")
for a_ in ax: a_.set_xlabel("frame"); a_.legend(fontsize=8)
plt.tight_layout(); plt.show()"""))
C.append(code(r"""ims, tit = [], []
for t in (180, 340, 420, 660, 780, 840):
    (ia, a), (_, b) = frames(t), frames(t + 3)
    res = [process_pair_v4(frames(s)[1], frames(s + 3)[1], preset("v4"), img_a=frames(s)[0]) for s in (t - 9, t - 6, t - 3, t)]
    m = track_memory(res, 3)[-1]
    g = gt[t]; im = overlay(ia, m)
    im[(g == 1) & (m == 0)] = (0, 255, 255)
    ims.append(im); tit.append(f"{t} : rouge = V4, jaune = manqué ; IoU {real_scores(m, g)['iou']:.2f}")
show(ims, tit, cols=3, h=2.8)"""))

C.append(md(r"""### 6.2 Scènes synthétiques avec relief"""))
C.append(code(r"""rows3 = B.run3d(seeds=(0, 1), out=ROOT / "outputs" / "benchmark3d.csv", include_v4=True)
B.summarize3d(rows3)"""))

C.append(md(r"""### 6.3 Synthèse

| | Vidéo réelle : IoU | Vidéo réelle : faux positifs | Synthétique : poteaux marqués à tort |
|---|---|---|---|
| v1 (OpenCV) | 0,21 | 9,9 % | 2 à 36 % |
| v2 (cours + idées) | 0,10 | 2,5 % | 67 à 95 % |
| v3 | 0,75 | 6,2 % | 2 à 7 % |
| **v4** | **0,84** | **3,1 %** | **0 à 2 %** |
| v4-cours (sans réseau) | 0,09 | 1,2 % | 0 à 3 % |

(chiffres des cellules ci-dessus ; les fourchettes synthétiques couvrent les quatre scènes non dégénérées)"""))

# ---------------------------------------------------------------- 7
C.append(md(r"""## 7. Limites, et ce qui est défendable dans le Rapport 2

**Limites mesurées**
* **Mouvement le long des droites épipolaires** : indiscernable du relief avec deux images (IoU ≈ 0 sur la scène dégénérée, pour toutes les versions). Il faut plus de deux images, ou une profondeur (voir le notebook 05).
* **Sans réseau, les objets ne sont pas remplis** : v4-cours ne garde que les parties qui bougent nettement (IoU 0,09, avec très peu de faux positifs, 1,2 %). La géométrie dit *ce qui bouge*, pas *où s'arrête l'objet*.
* **La v4 hérite des erreurs du réseau** : une instance mal découpée (frame 840) passe telle quelle dans le masque.
* **Panoramiques très rapides** (> 96 px entre deux images) : le recalage échoue, la garde coupe les nouvelles instances, et seule la mémoire prend le relais.

**Correspondance avec le cours**

| Élément de la V4 | Statut |
|---|---|
| coordonnées homogènes, hiérarchie des transformations, « simplest adequate model », recalage | 🟦 cours |
| droites $\tilde l$, Hough, $\tilde l_1 \times \tilde l_2$, $\tilde x_1 \times \tilde x_2$, $\tilde l' \sim H^{-\top}\tilde l$ | 🟦 cours |
| $\tilde x \sim K[R\|t]X$, $H_\Pi$, épipôle $e \sim Kt$ calculé comme un point de fuite | 🟦 dérivé du cours |
| composition des homographies (mémoire) | 🟦 cours |
| blocs, contraintes d'incidence, recherche épipolaire, droites rigides, cellules, mémoire | 💡 idées du projet sur des outils du cours |
| Sobel / NMS / hystérésis, pondération de Tukey | ⚠️ écrits à la main, hors cours |
| YOLO11-seg (instances), classes COCO | 🟧 extérieur |

Pour un rapport strictement « cours », la version à présenter est **v4-cours**, avec la v4 complète en comparaison, en expliquant ce que le réseau apporte (le remplissage) et ce qu'il coûte (dépendance, erreurs de découpe)."""))

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1], len(C), "cells")
