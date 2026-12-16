"""Builds notebooks/05_approche_libre.ipynb (then execute it with nbconvert)."""
import sys
import nbformat as nbf
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md

C = []
C.append(md(r"""# L'approche libre : comment je l'aurais fait

Les notebooks 01 à 04 suivent la contrainte du projet (utiliser le cours, montrer chaque idée). Ici, je repars de zéro **sans contrainte** : je prends, pour chaque sous-problème, l'outil que j'estime le meilleur aujourd'hui, et j'améliore jusqu'à ce que les mesures me satisfassent. Le code est dans `src/motion_free/`, indépendant de `src/motion_mask/`.

**Les principes que j'aurais posés dès le départ**
1. **Mesurer avant de construire.** Une vérité terrain réelle (ici 18 frames annotées) et une synthétique, avant tout réglage. C'est la plus grande différence avec le parcours v1 → v4, où la vérité réelle n'est arrivée qu'à la fin.
2. **Ne pas réinventer les briques difficiles.** Flot dense appris (RAFT), estimation robuste de la géométrie à deux vues (MAGSAC++), profondeur monoculaire (Depth Anything V2), segmentation d'instances et suivi (YOLO11m-seg + ByteTrack).
3. **Séparer « qu'est-ce qui viole la géométrie d'un monde immobile ? » de « où s'arrête l'objet ? ».** Le premier point est de la géométrie pixel par pixel, le second est un problème de reconnaissance.
4. **Décider par objet et dans le temps**, pas par pixel et par paire : un bras qui bouge suffit à rendre la personne mobile, et une personne qui s'arrête une demi-seconde ne doit pas clignoter.
5. **Traiter explicitement les cas dégénérés** : rotation pure, mouvement le long des droites épipolaires, panoramiques rapides.

**Plan** : 1. architecture · 2. chaque étape sur un exemple (avec le code) · 3. journal des itérations (chiffres reproduits) · 4. résultats et comparaison à la V4 · 5. coût · 6. limites."""))

C.append(code(r"""import sys, inspect, time
from pathlib import Path
import cv2, numpy as np
import matplotlib.pyplot as plt
from IPython.display import Code, display

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import warnings; warnings.filterwarnings("ignore")

from motion_free import flow as flow_mod, ego as ego_mod, depth as depth_mod
from motion_free.pipeline import FreeParams, FreeSegmenter
from motion_mask.evaluation import load_real_gt, real_scores
import eval_real as E

plt.rcParams["figure.dpi"] = 75
rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
def overlay(img, m, col=(0, 0, 255), a=0.5):
    o = img.copy(); s = m > 0
    o[s] = ((1 - a) * o[s] + a * np.array(col)).astype(np.uint8); return o
def show(imgs, titles, cols=None, h=3.4, cmap=None):
    cols = cols or len(imgs); rows = (len(imgs) + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(4.6 * cols, h * rows), squeeze=False)
    for a_ in ax.ravel(): a_.axis("off")
    for a_, im, t in zip(ax.ravel(), imgs, titles):
        a_.imshow(rgb(im) if im.ndim == 3 else im, cmap=cmap or "magma"); a_.set_title(t, fontsize=9)
    plt.tight_layout(); plt.show()
def source(f):
    display(Code(inspect.getsource(f), language="python"))

frames = E.Frames(); gt = load_real_gt()
CACHE = ROOT / "outputs" / "cache"      # RAFT flows and depth maps are cached here (git-ignored)
seg = FreeSegmenter(); seg.cache_dir = CACHE
get = lambda i: frames(i)[0]
print("profondeur disponible :", depth_mod.available())"""))

# ---------------------------------------------------------------- 1
C.append(md(r"""## 1. Architecture

```
image t ─┬─► RAFT t→t+s et t+s→t ─► cohérence avant/arrière ─► pixels fiables
         │        (s adaptatif : 1 si panoramique rapide, 6 si caméra quasi immobile, sinon 3)
         ├─► YOLO11m-seg + ByteTrack ─► objets suivis (identités stables)
         └─► Depth Anything V2 ─► disparité relative
                     │
 flot fiable hors objets ─► MAGSAC++ : F (translation + relief) ou H (rotation / scène plane)
                     │
 par pixel : z_épi = distance de Sampson à F / bruit    z_prof = écart à la loi « parallaxe ∝ profondeur »
                     │
 par objet suivi : part de ses pixels en violation ─► lissage + hystérésis dans le temps ─► mobile / immobile
                     │
 masque = objets mobiles (entiers) ∪ zones hors objets en forte violation (objets inconnus du détecteur)
```"""))

# ---------------------------------------------------------------- 2
C.append(md(r"""## 2. Chaque étape sur un exemple

Paire 500 → 503 : la caméra suit une personne qui **marche vers elle**. C'est le cas le plus difficile pour la géométrie à deux vues : ce mouvement se fait presque le long des droites épipolaires."""))
C.append(code(r"""T = 500
seg.reset()
for s in (T - 12, T - 9, T - 6, T - 3):        # history for the tracker and the hysteresis
    seg.process(get, s, 3)
r = seg.process(get, T, 3)
print(f"écart retenu : {r.extra['step']} images (flot médian {np.median(np.linalg.norm(r.flow, axis=2)):.1f} px)")
show([get(T), get(T + r.extra['step'])], [f"A = frame {T}", f"B = frame {T + r.extra['step']}"])"""))

C.append(md(r"""### 2.1 Flot dense appris (RAFT) et cohérence avant/arrière
**Pourquoi RAFT** : les méthodes locales (Lucas-Kanade, Farneback, la recherche par blocs) n'ont aucune information sur un mur uni ou un t-shirt sans motif ; RAFT compare toutes les paires de pixels et propage le mouvement dans les zones plates. **Cohérence avant/arrière** : on calcule aussi le flot B → A ; un pixel qui ne revient pas à son point de départ est occulté ou mal suivi et n'est pas utilisé. **Écart adaptatif** : au-delà de 40 px de flot médian (panoramique), RAFT et le mouvement propre des personnes deviennent illisibles, on passe à l'image suivante ; sous 2 px (caméra quasi fixe), on double l'écart pour que le mouvement s'accumule."""))
C.append(code(r"""def flow_color(f, mx=None):
    mag, ang = cv2.cartToPolar(f[..., 0], f[..., 1])
    hsv = np.zeros(f.shape[:2] + (3,), np.uint8); hsv[..., 0] = ang * 90 / np.pi; hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / (mx or np.percentile(mag, 99)) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
show([flow_color(r.flow), np.where(r.valid, 255, 0).astype(np.uint8)], ["flot RAFT A→B (teinte = direction)", f"pixels fiables ({100 * r.valid.mean():.0f} %)"], cmap="gray")
source(flow_mod.fb_consistency)"""))

C.append(md(r"""### 2.2 Mouvement de la caméra : F ou H, par MAGSAC++
Les points immobiles vérifient $x_B^\top F x_A = 0$ : leur flot peut avoir n'importe quelle longueur (profondeur) mais se termine sur la droite épipolaire. La **distance de Sampson** mesure l'écart à cette contrainte en pixels. **Choix** :
* $F$ est estimée sur **tous** les pixels fiables. Les objets immobiles devant les murs apportent la parallaxe qui contraint $F$ ; les murs seuls sont presque plans et laissent $F$ mal posée. Les objets en mouvement sont minoritaires et rejetés par MAGSAC++.
* $H$ remplace $F$ seulement si elle explique déjà ≥ 97 % des points compatibles avec $F$ (rotation pure, scène plane).
* **Essayé et rejeté** : choisir entre $F$ et $H$ par le critère GRIC (Torr). Dans ce couloir dominé par les murs, il choisissait $H$ trop souvent et les personnes immobiles en relief devenaient « mobiles »."""))
C.append(code(r"""source(ego_mod.estimate)
print(f"modèle : {r.ego.model}, bruit robuste {r.ego.sigma:.2f} px, {r.ego.n_inliers}/{r.ego.n_samples} échantillons cohérents")
show([np.clip(r.z, 0, 10)], ["z_épi = distance de Sampson / bruit (écrêté à 10)"])"""))

C.append(md(r"""### 2.3 Profondeur : lever l'ambiguïté le long des droites épipolaires
Sur cette paire, la personne qui avance **respecte** presque la contrainte épipolaire (z_épi faible sur elle) : avec deux images, elle ressemble à un point immobile plus proche. La profondeur monoculaire lève l'ambiguïté. Après recalage par l'homographie du plan dominant, le résidu d'un point immobile le long de sa droite épipolaire vaut $\gamma(x)\,|Hx - e'|$, avec $\gamma = a\cdot\text{disparité} + b + c_1x + c_2y$ (plan + parallaxe ; les 4 coefficients absorbent aussi l'ambiguïté affine de la disparité prédite). On ajuste cette loi de façon robuste sur le décor ; un pixel qui s'en écarte bouge.

Deux garde-fous, ajoutés après mesure : (1) la loi n'est appliquée que dans la plage de disparité du décor qui a servi à l'ajuster (pas d'extrapolation à une personne beaucoup plus proche) ; (2) elle n'est utilisée que si elle prédit au moins 2 px d'écart de parallaxe entre le proche et le lointain (sinon la translation est trop faible et le test tire au hasard)."""))
C.append(code(r"""disp = depth_mod.disparity(get(T))
zd = r.extra.get("z_depth")
show([disp, np.clip(zd if zd is not None else np.zeros_like(disp), 0, 10)], ["disparité (Depth Anything V2)", "z_prof = écart à la loi parallaxe ∝ profondeur"])
source(depth_mod.depth_residual)"""))

C.append(md(r"""### 2.4 Objets suivis et décision dans le temps
YOLO11m-seg donne les instances, ByteTrack leur identité d'une image à l'autre. Pour chaque objet (classes susceptibles de bouger), on mesure la part de ses pixels fiables (légèrement érodés) qui violent la géométrie (z_épi > 4 et > 1 px, ou z_prof > 4 et > 2 px). Cette part est lissée dans le temps ; l'objet devient mobile au-dessus de 10 %, et redevient immobile après 2 paires sous 4 %."""))
C.append(code(r"""source(FreeSegmenter.step)
for d in r.dets:
    e, sm, mv = r.track_state.get(d.track_id, (0, 0, False))
    print(f"objet {d.track_id} ({d.label}) : violation {100 * e:.0f} % cette paire, lissée {100 * sm:.0f} % -> {'MOBILE' if mv else 'immobile'}")
g = gt[T]; im = overlay(get(T), r.mask); im[(g == 1) & (r.mask == 0)] = (0, 255, 255)
show([im], [f"masque final ; IoU {real_scores(r.mask, g)['iou']:.2f} (jaune = manqué)"], h=4)"""))

# ---------------------------------------------------------------- 3
C.append(md(r"""## 3. Journal des itérations

Chaque étape a été gardée ou rejetée **sur la vérité terrain réelle**. Les variantes encore exprimables par des paramètres sont recalculées ici (le flot est en cache) ; les deux premières lignes sont l'historique des corrections de structure.

| Itération | Changement | IoU | faux pos. | Décision |
|---|---|---|---|---|
| 0 | F/H par GRIC, F sur le décor seul, pas d'a priori de classe | (essais à la main : personnes immobiles et plante marquées, bord droit marqué) | | réécrit |
| 1 | F sur tous les pixels + test de dégénérescence, marge de bord, classes mobiles, hystérésis 4 paires | 0,76 | 2,1 % | base |"""))
C.append(code(r"""variants = {
    "2. + écart adaptatif, hystérésis 2, sans profondeur": FreeParams(use_depth=False, depth_extrapolate=None, depth_min_parallax=0.0, min_flow=0.0, degenerate_on="all"),
    "3. + profondeur (sans garde-fou)":                    FreeParams(depth_extrapolate=None, depth_min_parallax=0.0, min_flow=0.0, degenerate_on="all"),
    "   essai : loi de profondeur ajustée objets compris": FreeParams(depth_extrapolate=None, depth_min_parallax=0.0, min_flow=0.0, depth_fit_objects=True, degenerate_on="all"),
    "   essai : normalisation par un anneau de décor":     FreeParams(depth_extrapolate=None, depth_min_parallax=0.0, min_flow=0.0, ring=25, degenerate_on="all"),
    "4. + garde-fous de la profondeur":                     FreeParams(min_flow=0.0, degenerate_on="all"),
    "5. + écart doublé si caméra quasi immobile":          FreeParams(degenerate_on="all"),
    "6. + dégénérescence jugée sur le décor = FINAL":       FreeParams(),
}
t0 = time.time()
rows = E.evaluate(list(variants), custom={k: ("free", v) for k, v in variants.items()}, out=ROOT / "outputs" / "eval_free_iterations.csv", verbose=False)
print(f"{'variante':55s}{'IoU':>6s}{'précision':>11s}{'rappel':>8s}{'faux pos. %':>12s}")
for m in variants:
    rr = [x for x in rows if x["method"] == m]; f = lambda k: np.nanmean([x[k] for x in rr])
    print(f"{m:55s}{f('iou'):6.2f}{f('precision'):11.2f}{f('recall'):8.2f}{f('fp_static'):12.2f}")
print(f"({time.time() - t0:.0f} s)")"""))
C.append(md(r"""**Lecture.**
* La **profondeur** est le gain principal : la personne qui marche vers la caméra (frame 500) passe de 0 à 0,97.
* **Ajuster la loi de profondeur objets compris** fait absorber cette même personne par la loi : rejeté.
* La **normalisation par un anneau** ne change rien : le test épipolaire n'avait pas d'erreur locale à compenser là où je le pensais.
* Les **garde-fous** et l'**écart adaptatif** retirent des faux positifs (la porte qu'on ouvre à la frame 100 en partie), sans perte.
* **Juger la dégénérescence sur le décor seul** (étape 6) : quand la caméra tourne sans se déplacer, $F$ est mal posée et peut « expliquer » le mouvement d'une personne. Le test « $H$ explique-t-elle presque tout ? » doit porter sur le décor seul, sinon la personne en mouvement le fait échouer. C'est la frame 140 (0,31 → 0,95) et la rotation pure du banc synthétique."""))

# ---------------------------------------------------------------- 4
C.append(md(r"""## 4. Résultats

### 4.1 Vidéo réelle : toutes les méthodes"""))
C.append(code(r"""all_rows = E.evaluate(["v1", "v3", "v4", "v4-cours"], out=ROOT / "outputs" / "eval_real_cmp.csv", verbose=False)
all_rows += [dict(x, method="libre") for x in rows if x["method"].startswith("6.")]
E.summarize(all_rows)
ts = sorted({x["frame"] for x in all_rows})
fig, ax = plt.subplots(1, 2, figsize=(14, 3.4))
for m in ["v1", "v4", "libre"]:
    ax[0].plot(ts, [next(x["iou"] for x in all_rows if x["method"] == m and x["frame"] == t) for t in ts], "o-", label=m)
    ax[1].plot(ts, [next(x["fp_static"] for x in all_rows if x["method"] == m and x["frame"] == t) for t in ts], "o-", label=m)
ax[0].set_title("IoU par frame"); ax[1].set_title("faux positifs (% des pixels immobiles)")
for a_ in ax: a_.set_xlabel("frame"); a_.legend(fontsize=8)
plt.tight_layout(); plt.show()"""))
C.append(code(r"""from motion_mask.pipeline_v4 import preset, process_pair_v4
from motion_mask.pipeline_v3 import track_memory
ims, tit = [], []
for t in (180, 340, 500, 660, 780, 840):
    seg.reset()
    for s in (t - 12, t - 9, t - 6, t - 3): seg.process(get, s, 3)
    mf = seg.process(get, t, 3).mask
    res = [process_pair_v4(frames(s)[1], frames(s + 3)[1], preset("v4"), img_a=frames(s)[0]) for s in (t - 9, t - 6, t - 3, t)]
    m4 = track_memory(res, 3)[-1]
    g = gt[t]
    for m, name in ((m4, "V4"), (mf, "libre")):
        im = overlay(get(t), m); im[(g == 1) & (m == 0)] = (0, 255, 255)
        ims.append(im); tit.append(f"{t} {name} : IoU {real_scores(m, g)['iou']:.2f}")
show(ims, tit, cols=4, h=2.6)"""))
C.append(md(r"""**Lecture.** Sur ces frames, l'approche libre donne des contours plus justes que la V4 (IoU 0,90 à 0,97, contre 0,61 à 0,94) et moins de faux positifs : la plante (780) et le mur à droite de la personne coupée par le bord (840) ne sont plus marqués. Deux défauts restent visibles : une fine bande en bas de l'image est manquée (le masque du détecteur s'arrête juste avant le bord), et, à la frame 180, une tache sur le mur est marquée (une zone hors objet en forte violation, sans doute une erreur de flot sur une surface brillante).

Sur les 18 frames, l'approche libre ne rate qu'une personne : à la frame 460, elle marche pendant un panoramique très rapide. La V4 l'attrape parce qu'elle prend un objet entier dès qu'il porte un peu de différence d'image, ce qui lui coûte aussi plus de faux positifs.

⚠️ À la frame 100, une bonne partie des « faux positifs » de l'approche libre est **la porte qu'on est en train d'ouvrir** : elle bouge vraiment, mais le protocole d'annotation ne marque que les personnes. Je n'ai pas modifié la vérité terrain après avoir vu les résultats."""))

C.append(md(r"""### 4.2 Scènes synthétiques avec relief
⚠️ Ces scènes sont des **photos collées sur des plans**. Le réseau de profondeur voit la photo du couloir comme un vrai couloir en 3D, alors qu'elle est plate : la profondeur y est fausse par construction. Les deux variantes sont donc montrées, avec et sans profondeur."""))
C.append(code(r"""import benchmark as B, csv
p3 = ROOT / "outputs" / "benchmark3d_free.csv"
rows3 = list(csv.DictReader(open(p3))) if p3.exists() else B.run3d_free(seeds=(0,))
for x in rows3:
    for k in ("iou", "pole_fp"): x[k] = float(x[k])
scs = list(dict.fromkeys(x["scenario"] for x in rows3))
print("colonnes :", " | ".join(scs))
for key, title in (("iou", "IoU médian"), ("pole_fp", "poteaux statiques marqués à tort")):
    print(f"\n{title}")
    for m in dict.fromkeys(x["method"] for x in rows3):
        print(f"  {m:26s}" + "".join(f"{np.median([x[key] for x in rows3 if x['method'] == m and x['scenario'] == s]):7.2f}" for s in scs))"""))
C.append(md(r"""**Lecture.** L'approche libre atteint 0,93 à 0,95 sur les quatre scènes non dégénérées, sans aucun poteau marqué. La V4 obtient 0,82 à 0,88 (un seul tirage ici, d'où des valeurs un peu différentes du notebook 04). La profondeur ne change rien sur ces scènes. Le cas dégénéré (une personne qui se déplace le long des droites épipolaires) reste à 0 pour toutes les méthodes : le seul outil qui le résout sur la vraie vidéo (la profondeur, frame 500) ne peut pas être testé ici, puisque la profondeur de ces scènes est fausse par construction."""))

# ---------------------------------------------------------------- 5
C.append(md(r"""## 5. Coût

Mesuré sur ce poste (2 cœurs CPU, sans GPU), à 640×360 :"""))
C.append(code(r"""a, b = get(300), get(303)
flow_mod.raft(a, b)                      # warm-up: loads the model (the flows above came from the cache)
t0 = time.time(); flow_mod.raft(a, b); t_raft = time.time() - t0
t0 = time.time(); depth_mod.disparity(a); t_depth = time.time() - t0
t0 = time.time(); seg.tracker(a); t_det = time.time() - t0
t0 = time.time(); process_pair_v4(frames(300)[1], frames(303)[1], preset("v4"), img_a=a); t_v4 = time.time() - t0
print(f"RAFT (un sens) : {t_raft:.1f} s  ×2 (avant/arrière)")
print(f"Depth Anything V2 Small : {t_depth:.2f} s ; YOLO11m-seg + suivi : {t_det:.2f} s")
print(f"=> approche libre ≈ {2 * t_raft + t_depth + t_det:.1f} s par paire ; V4 : {t_v4:.2f} s par paire")"""))
C.append(md(r"""Sur GPU, RAFT tourne en quelques dizaines de millisecondes : l'approche libre serait alors proche du temps réel. Sur ce CPU, elle est environ 20 fois plus lente que la V4."""))

# ---------------------------------------------------------------- 6
C.append(md(r"""## 6. Bilan et limites

| | Vidéo réelle : IoU | Faux positifs | Synthétique (4 scènes non dégénérées) | Temps / paire (CPU) |
|---|---|---|---|---|
| V4 (notebook 04) | 0,84 | 3,1 % | 0,82 à 0,88 | ≈ 1 s |
| **Approche libre** | **0,88** | **1,9 %** | **0,93 à 0,95** | ≈ 19 s |

**Ce qui fait la différence**, par ordre d'importance mesurée :
1. **La décision par objet dans le temps**, commune aux deux approches ; c'est elle qui donne des personnes entières.
2. **Un vrai modèle de caméra** : $F$ estimée sur tous les pixels fiables, avec un test de dégénérescence fait sur le décor seul. Les personnes immobiles en relief ne sont plus marquées, et la rotation pure est gérée (frame 140 : 0,31 → 0,95).
3. **La profondeur monoculaire**, qui lève l'ambiguïté du mouvement le long des droites épipolaires (frame 500 : 0 → 0,97).
4. **Le flot dense appris**, qui rend mesurables les zones unies et donne des violations propres, donc peu de faux positifs.

**Limites, dites franchement**
* **Coût** : RAFT sur CPU domine (environ 9 s par sens sur ce poste). Sur GPU, ce serait proche du temps réel.
* **Panoramique très rapide avec une personne qui marche** (frame 460) : raté.
* **Trois réseaux pré-entraînés** : leurs erreurs passent dans le masque (masque de détecteur trop court en bas de l'image), et seules les classes COCO sont complétées en objets entiers (les autres objets ne sont que des taches de violation).
* **Évaluation** : 18 frames d'une seule vidéo, annotées en partie avec SAM (ce qui avantage les méthodes à base de segmentation). Les réglages ont été choisis sur ces mêmes 18 frames : il y a un risque de sur-ajustement. Le banc synthétique, jamais utilisé pour régler, sert de contrôle indépendant ; il confirme le classement.

**Si je continuais** : évaluer sur un jeu public avec caméra mobile (DAVIS par exemple) et sur d'autres vidéos ; propager les masques d'objets dans le temps avec SAM 2 au lieu d'un détecteur image par image ; utiliser plus de deux images pour la géométrie (ajustement de faisceaux local) ; passer sur GPU."""))

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1], len(C), "cells")
