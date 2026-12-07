"""Test des descripteurs de squelette + aperçu visuel (outputs/skeleton_demo.png)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from core.preprocess import lister_images, pretraiter, classe_de
from core import shape_desc as SH, skeleton_desc as SK

BASE = os.path.dirname(os.path.abspath(__file__))
fs = lister_images(os.path.join(BASE, "data", "Formes"))
cl = np.array([classe_de(f) for f in fs])
masques = [pretraiter(f) for f in fs]

D = {n: [] for n in SK.NOMS}
F = []
for m in masques:
    d = SK.descripteurs_squelette(m)
    for n in SK.NOMS:
        D[n].append(d[n])
    F.append(SH.vecteur_forme(m))
D = {n: np.array(v) for n, v in D.items()}
F = np.array(F)
for n, v in D.items():
    print(f"{n:12s} {v.shape}  NaN: {np.isnan(v).sum()}  inf: {np.isinf(v).sum()}")

def evalP(X, k=10):
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    d = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(d, np.inf)
    ok = []
    for i in range(len(X)):
        if cl[i] == "car":
            continue
        idx = np.argsort(d[i])[:k]
        ok.append((cl[idx] == cl[i]).mean())
    return np.mean(ok)

print("\nAperçu P@10 (leave-one-out, Euclidienne, z-score) :")
for n in SK.NOMS:
    print(f"  {n:12s} {evalP(D[n]):.3f}")
S = np.hstack([D[n] for n in SK.NOMS])
print(f"  squelette    {evalP(S):.3f}")
print(f"  forme        {evalP(F):.3f}")
print(f"  forme+squel. {evalP(np.hstack([F, S])):.3f}")

# aperçu visuel : forme en gris + squelette en rouge, extrémités en vert, jonctions en bleu
vignettes = []
for i in list(range(0, len(fs), 15))[:12]:
    m = masques[i]
    sq = SK.squelette(m)
    img = cv2.cvtColor((m * 0.35).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img[sq > 0] = (0, 0, 255)
    img[(SK._voisins(sq) == 1) & (sq > 0)] = (0, 255, 0)
    img[(SK._voisins(sq) >= 3) & (sq > 0)] = (255, 0, 0)
    vignettes.append(img)
os.makedirs(os.path.join(BASE, "outputs"), exist_ok=True)
out = os.path.join(BASE, "outputs", "skeleton_demo.png")
cv2.imwrite(out, np.vstack([np.hstack(vignettes[:6]), np.hstack(vignettes[6:])]))
print("\nImage enregistrée :", out)
