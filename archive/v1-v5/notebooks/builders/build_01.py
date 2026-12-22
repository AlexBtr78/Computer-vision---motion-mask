"""Builds notebooks/01_step_by_step.ipynb (not executed here)."""
import sys
import nbformat as nbf
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md

cells = []

# --------------------------------------------------------------------------- intro
cells.append(md(r"""# Pipeline pas à pas : masque de mouvement avec caméra mobile

Ce notebook déroule **une seule paire de frames** (A puis B) étape par étape, en isolant chaque idée de `src/motion_mask/`. Chaque section est étiquetée :

- 🟦 **Cours** : repose sur *Scene Geometry I / II* (avec la diapo ou la formule concernée) ;
- 🟧 **Extérieur** : outil ou méthode qui n'est pas dans le cours (OpenCV, RANSAC, flot optique...).

Le tableau récapitulatif est en fin de notebook ; la version maintenue est dans `docs/course_vs_external.md`.

**Fil conducteur.** Quand la caméra bouge, *tous* les pixels bougent. On modélise d'abord le mouvement dû à la caméra par une transformation 2D `H`, on « annule » ce mouvement en recalant B sur A, et ce qui bouge encore après recalage est un objet en mouvement.

Paramètres à modifier juste en dessous : la frame de départ `FRAME_A` (segment facile : environ 70 à 110) et l'écart `STEP` entre les deux frames."""))

cells.append(code(r"""import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

from motion_mask.registration import lk_correspondences, _fit, fit_simplest_model, map_points
from motion_mask.flow import dense_flow, homography_flow, compose_flow, flow_to_bgr
from motion_mask.pipeline import Params, process_pair, _clean

plt.rcParams["figure.dpi"] = 75

VIDEO = ROOT / "data/raw/indoor_hallway_handheld_30s.mp4"
FRAME_A = 70      # première frame de la paire (segment facile : ~70 à 110)
STEP = 6          # B = frame FRAME_A + STEP  (6 frames = 0,2 s à 30 fps)
WIDTH = 640       # résolution de travail (px)


def load_frame(idx):
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    assert ok, f"cannot read frame {idx}"
    s = WIDTH / f.shape[1]
    small = cv2.resize(f, (WIDTH, round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


img_a, gray_a = load_frame(FRAME_A)
img_b, gray_b = load_frame(FRAME_A + STEP)
H_IMG, W_IMG = gray_a.shape

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].imshow(rgb(img_a)); ax[0].set_title(f"A = frame {FRAME_A}")
ax[1].imshow(rgb(img_b)); ax[1].set_title(f"B = frame {FRAME_A + STEP}")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()"""))

# --------------------------------------------------------------------------- step 1
cells.append(md(r"""## 1. Coordonnées homogènes et transformation d'un point  🟦 Cours

*Scene Geometry I : « Homogeneous coordinates », « 2D points », « 2D translation », « Projective transformation »*

Un pixel $(x, y)$ s'écrit en homogène $\tilde{x} = (x, y, 1)$, défini à un facteur non nul près. Une transformation 2D est une matrice $3\times3$ : $\tilde{x}' = \tilde{H}\,\tilde{x}$. On revient aux pixels en divisant par la dernière composante $\tilde{w}$.

- une **translation** a $\tilde{w}' = 1$ : rien à diviser ;
- une transformation **projective** (homographie, 9 paramètres mais 8 DoF) peut donner $\tilde{w}' \neq 1$ : la division fait apparaître la perspective."""))

cells.append(code(r"""x = np.array([320.0, 180.0, 1.0])               # un pixel de A en coordonnées homogènes

T = np.array([[1, 0, 5],
              [0, 1, -3],
              [0, 0, 1.0]])                      # translation (tx=5, ty=-3), cf. cours "(1) 2D translation"
print("translation :", T @ x, "-> pixel", (T @ x)[:2])

Hp = np.array([[1.0, 0.0, 5.0],
               [0.0, 1.0, -3.0],
               [2e-4, 1e-4, 1.0]])               # un peu de perspective (h20, h21 != 0)
xp = Hp @ x
print("projective  :", xp, "-> pixel", xp[:2] / xp[2], "(division par w' =", round(xp[2], 4), ")")"""))

# --------------------------------------------------------------------------- step 2
cells.append(md(r"""## 2. Correspondances entre A et B  🟧 Extérieur

Pour estimer la transformation, il faut des paires de points $(x_A, x_B)$ qui montrent le même point de la scène. Le cours donne la recette (*« Find matches »*, slide *Geometric transformations in learning-based vision*) sans imposer l'outil.

Ici : coins de Shi-Tomasi dans A, suivis jusqu'à B par Lucas-Kanade pyramidal, puis contrôle *forward-backward* (on suit B→A et on garde le point s'il revient à moins de 0,75 px). Ce sont des fonctions OpenCV, hors cours.

Flèches jaunes = déplacement de chaque point, **multiplié par 3** pour être visible."""))

cells.append(code(r"""src, dst = lk_correspondences(gray_a, gray_b)
d = np.linalg.norm((dst - src).reshape(-1, 2), axis=1)
print(f"{len(src)} correspondances | déplacement médian {np.median(d):.1f}px, max {d.max():.1f}px")

q = (dst - src).reshape(-1, 2)
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.imshow(rgb(img_a))
ax.quiver(src[:, 0, 0], src[:, 0, 1], q[:, 0], q[:, 1], angles="xy", scale_units="xy",
          scale=1 / 3, color="yellow", width=0.003)
ax.set_title("Points suivis de A vers B (flèches x3)"); ax.axis("off"); plt.show()"""))

# --------------------------------------------------------------------------- step 3
cells.append(md(r"""## 3. Choisir le modèle : la hiérarchie des transformations 2D  🟦 Cours + 🟧 RANSAC

🟦 *Scene Geometry I : « Hierarchy of 2D transformations » et tableau « Application: image registration »*

| modèle | DoF | ce qu'il préserve |
|---|---|---|
| similarité | 4 | angles, rapports de longueurs |
| affine | 6 | parallélisme |
| projective (homographie) | 8 | alignement, birapport |

Règle du cours : *« Choose the simplest adequate model »*. Un modèle plus riche s'ajuste toujours au moins aussi bien, mais il extrapole mal quand les points sont peu nombreux ou concentrés. Le code ajuste les trois et garde **le plus simple qui explique au moins 92 % des inliers du meilleur**.

🟧 L'ajustement robuste (rejet des points aberrants) utilise RANSAC ; le cours dit seulement *« reject outliers »*. Seuil : 3 px."""))

cells.append(code(r"""DOF = {"similarity": 4, "affine": 6, "projective": 8}
fits = {}
for name in DOF:
    Hn, inl_n = _fit(name, src, dst, 3.0)
    proj = cv2.perspectiveTransform(src[inl_n], Hn)
    rms = np.sqrt(np.mean(np.sum((proj - dst[inl_n]) ** 2, axis=2)))
    fits[name] = (Hn, inl_n)
    print(f"{name:11s} DoF={DOF[name]}  inliers {inl_n.sum():4d}/{len(src)}  RMS {rms:.2f}px")

name, H, inl = fit_simplest_model(src, dst, 3.0)
print("\n-> modèle retenu :", name)
print(np.round(H, 4))"""))

# --------------------------------------------------------------------------- step 4
cells.append(md(r"""## 4. Évaluer le recalage : erreurs résiduelles  🟦 Cours

*Scene Geometry I : « Evaluate alignment: measure residual errors and verify the model assumptions »*

Pour chaque correspondance on compare $H\,x_A$ avec $x_B$. Les points **cohérents** avec $H$ (inliers) sont le décor immobile. Les points **incohérents** sont soit des erreurs de suivi, soit des points qui bougent par eux-mêmes, par exemple sur une personne. C'est déjà un premier détecteur de mouvement, mais très clairsemé."""))

cells.append(code(r"""proj_all = cv2.perspectiveTransform(src, H)
err_all = np.linalg.norm((proj_all - dst).reshape(-1, 2), axis=1)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].imshow(rgb(img_a))
ax[0].scatter(src[inl, 0, 0], src[inl, 0, 1], s=6, c="lime", label=f"inliers ({inl.sum()})")
ax[0].scatter(src[~inl, 0, 0], src[~inl, 0, 1], s=10, c="red", label=f"outliers ({(~inl).sum()})")
ax[0].legend(loc="lower right"); ax[0].axis("off"); ax[0].set_title("Points cohérents / incohérents avec H")
ax[1].hist(np.clip(err_all, 0, 15), bins=60, color="gray")
ax[1].axvline(3.0, color="r", ls="--", label="seuil RANSAC 3 px")
ax[1].set_xlabel("erreur ||H x_A - x_B|| (px)"); ax[1].set_ylabel("nb de points"); ax[1].legend()
ax[1].set_title("Erreurs résiduelles (tronquées à 15 px)")
plt.tight_layout(); plt.show()"""))

# --------------------------------------------------------------------------- step 5
cells.append(md(r"""## 5. Le mouvement dû à la caméra, pixel par pixel  🟦 Cours

On applique $H$ à **chaque** pixel de A (pas seulement aux points suivis) : $\tilde{x}' = \tilde{H}\tilde{x}$, puis division par $\tilde{w}'$. Le déplacement $x' - x$ est le *flot induit par la caméra*. Couleur = direction, luminosité = amplitude.

Les pixels dont l'image tombe hors de B sont marqués invalides : on ne peut rien décider pour eux."""))

cells.append(code(r"""flow_h, valid = homography_flow(H, gray_a.shape)
mag_h = np.linalg.norm(flow_h, axis=2)
print(f"flot caméra : médian {np.median(mag_h):.1f}px, max {mag_h.max():.1f}px | pixels qui sortent du champ : {100*(~valid).mean():.1f}%")

corners = np.float32([[0, 0], [W_IMG - 1, 0], [W_IMG - 1, H_IMG - 1], [0, H_IMG - 1], [W_IMG / 2, H_IMG / 2]])
print("coins et centre de A  ->  position dans B :")
print(np.round(np.hstack([corners, map_points(H, corners)]), 1))

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].imshow(rgb(img_a)); ax[0].set_title("A"); ax[0].axis("off")
ax[1].imshow(rgb(flow_to_bgr(flow_h, max_mag=max(5.0, np.percentile(mag_h, 99)))))
ax[1].set_title("Flot induit par la caméra (modèle H)"); ax[1].axis("off")
plt.tight_layout(); plt.show()"""))

# --------------------------------------------------------------------------- step 6
cells.append(md(r"""## 6. Pourquoi on ne compare pas directement avec le flot optique  🟧 Extérieur

Idée naïve : mesurer le flot réel $F$ entre A et B (Farneback) et marquer « mobile » tout pixel où $F \neq$ flot de la caméra.

Problème rencontré sur cette vidéo : les **murs blancs et la porte noire n'ont pas de texture**. Sans texture, le flot optique n'a rien à accrocher et vaut ≈ 0, même quand la caméra bouge. Le décor entier est alors pris pour un objet mobile (on avait 40 à 90 % de l'image en « mouvement »).

Vérification chiffrée sur les pixels *sans texture* (gradient faible) :"""))

cells.append(code(r"""f_raw = dense_flow(gray_a, gray_b)

grad = cv2.GaussianBlur(gray_a, (5, 5), 0).astype(np.float32)
gmag = np.hypot(cv2.Sobel(grad, cv2.CV_32F, 1, 0), cv2.Sobel(grad, cv2.CV_32F, 0, 1))
flat = (gmag < np.percentile(gmag, 30)) & valid

print(f"pixels sans texture : {flat.mean()*100:.0f}% de l'image")
print(f"  flot caméra prédit par H     : médian {np.median(np.linalg.norm(flow_h, axis=2)[flat]):.2f}px")
print(f"  flot mesuré (Farneback brut) : médian {np.median(np.linalg.norm(f_raw, axis=2)[flat]):.2f}px")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].imshow(flat, cmap="gray"); ax[0].set_title("pixels sans texture (blanc)")
ax[1].imshow(rgb(flow_to_bgr(f_raw, max_mag=max(5.0, np.percentile(mag_h, 99)))))
ax[1].set_title("flot mesuré brut : ~0 sur les surfaces plates")
ax[2].imshow(rgb(flow_to_bgr(flow_h, max_mag=max(5.0, np.percentile(mag_h, 99)))))
ax[2].set_title("flot prédit par H (rappel)")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()"""))

# --------------------------------------------------------------------------- step 7
cells.append(md(r"""## 7. Recaler B sur A  🟦 Cours (modèle) + 🟧 `warpPerspective` (implémentation)

On rééchantillonne B pour qu'un pixel $x$ de A et le pixel $B_w(x) = B(Hx)$ correspondent au même point **si la scène est immobile**. Après recalage, un point statique ne bouge plus : la différence $|A - B_w|$ doit être faible sur le décor, et rester élevée sur ce qui bouge réellement."""))

cells.append(code(r"""B_w = cv2.warpPerspective(gray_b, H, (W_IMG, H_IMG),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
valid8 = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

d_before = cv2.absdiff(gray_a, gray_b)
d_after = cv2.absdiff(gray_a, B_w)
print(f"différence moyenne |A-B|   (sans recalage) : {d_before[valid8].mean():.1f}")
print(f"différence moyenne |A-B_w| (avec recalage) : {d_after[valid8].mean():.1f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].imshow(d_before, cmap="magma", vmin=0, vmax=60); ax[0].set_title("|A - B| : tout bouge")
ax[1].imshow(d_after, cmap="magma", vmin=0, vmax=60); ax[1].set_title("|A - B recalée| : il reste ce qui bouge vraiment")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()"""))

# --------------------------------------------------------------------------- step 8
cells.append(md(r"""## 8. Flot optique après recalage = mouvement propre des objets  🟧 Extérieur

On mesure maintenant le flot entre A et $B_w$ (même Farneback). Dans la zone sans texture, « flot nul » devient la bonne réponse : un mur immobile a un flot nul **après** recalage. Sur un objet mobile, le flot qui reste est son mouvement propre, caméra retirée.

Le flot total d'un pixel (utile pour la visualisation et pour suivre une zone) se recompose avec $H$ : $x \mapsto H(x + r(x))$."""))

cells.append(code(r"""flow_res = dense_flow(gray_a, B_w)
resid = np.linalg.norm(flow_res, axis=2)
flow_total = compose_flow(H, flow_res)

print(f"pixels sans texture : flot résiduel médian {np.median(resid[flat]):.3f}px (la bonne réponse pour un mur immobile est 0)")
print(f"  pour comparaison, écart brut |mesuré - caméra| avant recalage : {np.median(np.linalg.norm(f_raw - flow_h, axis=2)[flat]):.2f}px")
print(f"flot résiduel sur toute l'image : médian {np.median(resid[valid8]):.3f}px, 99e centile {np.percentile(resid[valid8], 99):.1f}px")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].imshow(rgb(flow_to_bgr(flow_res, max_mag=10.0))); ax[0].set_title("flot résiduel (mouvement propre)")
im = ax[1].imshow(np.clip(resid, 0, 10), cmap="viridis"); ax[1].set_title("amplitude (px, tronquée à 10)")
plt.colorbar(im, ax=ax[1], fraction=0.046)
ax[2].imshow(rgb(flow_to_bgr(flow_total, max_mag=max(5.0, np.percentile(mag_h, 99))))); ax[2].set_title("flot total = caméra + mouvement propre")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()"""))

# --------------------------------------------------------------------------- step 9
cells.append(md(r"""## 9. Du flot résiduel au masque binaire  🟧 Extérieur

1. **Seuil** : résiduel > `resid_thresh` (2,5 px) et pixel valide ;
2. **Ouverture** : supprime les structures plus fines que `open_px` (arêtes de cadres de porte, effet de parallaxe) ;
3. **Fermeture** : relie les morceaux d'un même corps ;
4. **Remplissage des trous** : l'intérieur d'un vêtement uni n'a pas de texture donc pas de flot mesurable ; seul le contour est détecté, on remplit ce que le contour encercle ;
5. **Filtre d'aire** : élimine les petites taches.

Chaque étape est visible ci-dessous. Les paramètres sont dans `Params`."""))

cells.append(code(r"""from motion_mask.pipeline import _fill_holes

p = Params()
raw = ((resid > p.resid_thresh) & valid8).astype(np.uint8) * 255
opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.open_px, p.open_px)))
closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.close_px, p.close_px)))
filled = _fill_holes(closed)
final = _clean(raw, p)

panels = [("1. seuil", raw), ("2. ouverture", opened), ("3. fermeture", closed),
          ("4. trous remplis", filled), ("5. filtre d'aire = masque", final)]
fig, ax = plt.subplots(1, 5, figsize=(16, 2.8))
for a, (t, m) in zip(ax, panels):
    a.imshow(m, cmap="gray"); a.set_title(f"{t}\n{(m > 0).mean()*100:.1f}% de l'image", fontsize=9); a.axis("off")
plt.tight_layout(); plt.show()"""))

cells.append(md(r"""### Pipeline complète sur la même paire

`process_pair` enchaîne les étapes 2 à 9 et ajoute un **raffinement** : une fois le premier masque obtenu, `H` est ré-estimée en ignorant les zones mobiles (un grand objet au premier plan peut sinon tirer l'estimation de `H` vers son propre mouvement), puis le masque est recalculé.

Deux choses à attendre : le modèle retenu peut différer de celui de l'étape 3 (sans les points de la personne, un modèle plus simple suffit) ; et des taches isolées sur des structures fines ou proches de la caméra sont des faux positifs de parallaxe, pas des objets mobiles (par exemple, avec `FRAME_A = 70`, la tige verticale à droite de la porte)."""))

cells.append(code(r"""res = process_pair(gray_a, gray_b, Params())
print(f"modèle {res.reg.model} | inliers {res.reg.n_inliers}/{res.reg.n_matches} | RMS {res.reg.rms_error:.2f}px | masque {100*(res.mask>0).mean():.1f}% de l'image")

ov = img_a.copy()
ov[res.mask > 0] = (0.5 * ov[res.mask > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
cnts, _ = cv2.findContours(res.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(ov, cnts, -1, (0, 255, 255), 1)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].imshow(rgb(ov)); ax[0].set_title("masque sur A"); ax[1].imshow(res.mask, cmap="gray"); ax[1].set_title("masque binaire (résultat final)")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()"""))

# --------------------------------------------------------------------------- step 10
cells.append(md(r"""## 10. Retrouver une zone de pixels de A dans B  🟦 Cours + 🟧 Extérieur

C'est la question de départ : *où va une zone de pixels d'une frame à l'autre ?*

- **Zone sur le décor immobile** : 🟦 on transforme ses sommets par $H$ (`map_points`). C'est exactement $\tilde{x}' = \tilde{H}\tilde{x}$.
- **Zone sur un objet mobile** : $H$ ne suffit plus (elle ne décrit que la caméra). On utilise 🟧 le flot total : on déplace la zone du flot médian qu'elle contient.

Contour blanc = zone dans A (à la même position dans B pour comparaison), rouge = prédiction par $H$, cyan = prédiction par le flot total. Les vues sont **zoomées** : les écarts ne font que quelques pixels. Ce sont des prédictions du modèle, pas une vérité terrain : c'est à toi de juger visuellement lequel suit l'objet."""))

cells.append(code(r"""mask = res.mask
n, lab, st, _ = cv2.connectedComponentsWithStats(mask)

# zone mobile : cœur de la plus grande composante du masque
i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else None
if i is not None:
    x0, y0, w0, h0 = st[i, :4]
    mx, my = int(0.25 * w0), int(0.25 * h0)
    zone_moving = np.float32([[x0 + mx, y0 + my], [x0 + w0 - mx, y0 + my],
                              [x0 + w0 - mx, y0 + h0 - my], [x0 + mx, y0 + h0 - my]])

# zone statique : carré centré sur le point le plus éloigné du masque
dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5)
dist[~valid8] = 0
margin = 60                                    # reste à l'écart des bords de l'image
dist[:margin] = 0; dist[-margin:] = 0; dist[:, :margin] = 0; dist[:, -margin:] = 0
cy, cx = np.unravel_index(np.argmax(dist), dist.shape)
r = float(min(30, 0.8 * dist[cy, cx]))
zone_static = np.float32([[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]])


def map_by_flow(zone, flow):
    # déplace la zone du flot médian des pixels qu'elle contient
    m = np.zeros(flow.shape[:2], np.uint8)
    cv2.fillPoly(m, [zone.astype(np.int32)], 1)
    v = np.median(flow[m > 0], axis=0)
    return zone + v


def draw(ax, zone, title, pad=45):
    ax.imshow(rgb(img_b))
    for pts, col, lab_ in [(zone, "white", "zone dans A"),
                           (map_points(H, zone), "red", "par H"),
                           (map_by_flow(zone, flow_total), "cyan", "par flot total")]:
        ax.plot(*np.vstack([pts, pts[:1]]).T, color=col, lw=1.6, label=lab_)
    lo, hi = zone.min(axis=0) - pad, zone.max(axis=0) + pad          # zoom autour de la zone
    ax.set_xlim(max(lo[0], 0), min(hi[0], W_IMG)); ax.set_ylim(min(hi[1], H_IMG), max(lo[1], 0))
    ax.set_title(title); ax.legend(loc="lower right", fontsize=8); ax.axis("off")


fig, ax = plt.subplots(1, 2 if i is not None else 1, figsize=(12, 5), squeeze=False)
draw(ax[0, 0], zone_static, "zone sur le décor immobile")
if i is not None:
    draw(ax[0, 1], zone_moving, "zone sur l'objet mobile")
plt.tight_layout(); plt.show()

if i is not None:
    gap = np.linalg.norm(map_points(H, zone_moving).mean(0) - map_by_flow(zone_moving, flow_total).mean(0))
    print(f"zone mobile : H et flot total divergent de {gap:.1f}px, H ne voit que la caméra, le flot total ajoute le mouvement propre de l'objet")"""))

# --------------------------------------------------------------------------- recap
cells.append(md(r"""## Récapitulatif : cours vs extérieur

| Étape | 🟦 Cours (Scene Geometry I / II) | 🟧 Extérieur |
|---|---|---|
| 1. Coordonnées homogènes | $\tilde{x}' = \tilde{H}\tilde{x}$, division par $\tilde{w}$ | - |
| 2. Correspondances | principe « find matches » | coins Shi-Tomasi, Lucas-Kanade, contrôle forward-backward |
| 3. Choix du modèle | hiérarchie similarité < affine < projective, *simplest adequate model* | RANSAC |
| 4. Évaluation | erreurs résiduelles, vérification des hypothèses | - |
| 5. Flot de la caméra | application de $H$ à chaque pixel | - |
| 6-8. Recalage et flot propre | modèle du recalage | `warpPerspective`, flot de Farneback |
| 9. Masque | - | seuil, morphologie, composantes connexes |
| 10. Suivi d'une zone | $\tilde{x}' = \tilde{H}\tilde{x}$ (décor) | flot total (objets mobiles) |

**Limite de modèle à garder en tête** (cours : *différentes vues d'une surface plane → homographie*) : une seule homographie décrit exactement une scène plane ou une caméra qui ne fait que tourner. Les structures hors du plan dominant (cadres de porte, meubles) laissent des résidus de parallaxe et produisent des faux positifs.

**Pour aller plus loin** : changer `FRAME_A` (70 à 110 est le segment facile (à partir de ~112 la caméra tourne vite et le recalage devient fragile) ; essaie 120, 200, 450 ou 600 pour voir la méthode se dégrader), `STEP`, ou les seuils de `Params`."""))

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
out = sys.argv[1]
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
