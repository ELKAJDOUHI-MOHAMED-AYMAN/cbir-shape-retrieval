"""Lance l'évaluation complète : tableaux dans le terminal + fichiers dans outputs/ (csv, json, png)."""
import os, sys, json, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core.index import Index, construire_index, TYPES
from core.search import DISTANCES
from core.evaluate import evaluer_tout, evaluer_ponderation, matrice_confusion

BASE = os.path.dirname(os.path.abspath(__file__))
DOSSIER = os.path.join(BASE, "data", "Formes")
FICHIER_INDEX = os.path.join(BASE, "data", "features.npz")
SORTIE = os.path.join(BASE, "outputs")
os.makedirs(SORTIE, exist_ok=True)

idx = Index.charger(FICHIER_INDEX) if os.path.exists(FICHIER_INDEX) else construire_index(DOSSIER, FICHIER_INDEX)
res = evaluer_tout(idx)
COLS = ["mAP", "P@5", "P@10", "R@10", "R-prec", "top1", "bullseye"]

# ---------------- tableau principal ----------------
print("\n=== Comparaison (leave-one-out, 179 requêtes ; la classe 'car' n'est pas utilisée comme requête) ===\n")
print(f"{'Vecteur':<11}{'Distance':<11}" + "".join(f"{c:>9}" for c in COLS))
for t in TYPES:
    for d in DISTANCES:
        r = res[(t, d)]["resume"]
        print(f"{t:<11}{d:<11}" + "".join(f"{r[c]:>9.3f}" for c in COLS))
    print()

with open(os.path.join(SORTIE, "tableau_comparaison.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["vecteur", "distance"] + COLS)
    for t in TYPES:
        for d in DISTANCES:
            w.writerow([t, d] + [round(res[(t, d)]["resume"][c], 4) for c in COLS])

# ---------------- par classe (Euclidienne) ----------------
classes = sorted(set(c for c in idx.classes if idx.classes.count(c) > 1))
print("=== AP par classe (distance euclidienne) ===\n")
print(f"{'Classe':<11}" + "".join(f"{t:>11}" for t in TYPES))
for c in classes:
    print(f"{c:<11}" + "".join(f"{res[(t, 'euclidean')]['par_classe'][c]['AP']:>11.3f}" for t in TYPES))
with open(os.path.join(SORTIE, "par_classe.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["classe"] + [f"AP_{t}" for t in TYPES])
    for c in classes:
        w.writerow([c] + [round(res[(t, 'euclidean')]['par_classe'][c]['AP'], 4) for t in TYPES])

# ---------------- expérience : pondération du squelette ----------------
print("\n=== Expérience : concat = [forme, alpha x squelette] (euclidienne) ===\n")
print(f"{'alpha':<8}" + "".join(f"{c:>9}" for c in ["mAP", "P@10", "bullseye"]))
pond = evaluer_ponderation(idx)
for a, r in pond.items():
    print(f"{a:<8}" + "".join(f"{r[c]:>9.3f}" for c in ["mAP", "P@10", "bullseye"]))

# ---------------- JSON (pour l'interface web) ----------------
js = {"table": [{"vector": t, "distance": d, **{k: round(v, 4) for k, v in res[(t, d)]["resume"].items()}}
                for t in TYPES for d in DISTANCES],
      "per_class": {d: {t: {c: round(res[(t, d)]["par_classe"][c]["AP"], 4) for c in classes} for t in TYPES}
                    for d in DISTANCES},
      "weighting": {str(a): {k: round(v, 4) for k, v in r.items()} for a, r in pond.items()}}
with open(os.path.join(SORTIE, "evaluation.json"), "w", encoding="utf-8") as f:
    json.dump(js, f, indent=2)

# ---------------- figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
larg = 0.25
for j, d in enumerate(DISTANCES):
    ax[0].bar(np.arange(3) + j * larg, [res[(t, d)]["resume"]["mAP"] for t in TYPES], larg, label=d)
    ax[1].bar(np.arange(3) + j * larg, [res[(t, d)]["resume"]["P@10"] for t in TYPES], larg, label=d)
for a_, titre in zip(ax, ["mAP", "Précision@10"]):
    a_.set_xticks(np.arange(3) + larg); a_.set_xticklabels(TYPES); a_.set_ylim(0, 1); a_.set_title(titre)
    a_.grid(axis="y", alpha=.3); a_.legend(loc="lower center", ncol=3)
plt.tight_layout(); plt.savefig(os.path.join(SORTIE, "comparaison.png"), dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(11, 4.2))
larg = 0.27
for j, t in enumerate(TYPES):
    ax.bar(np.arange(len(classes)) + j * larg, [res[(t, "euclidean")]["par_classe"][c]["AP"] for c in classes], larg, label=t)
ax.set_xticks(np.arange(len(classes)) + larg); ax.set_xticklabels(classes)
ax.set_ylim(0, 1); ax.set_title("AP par classe (distance euclidienne)"); ax.grid(axis="y", alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(SORTIE, "par_classe.png"), dpi=130); plt.close()

fig, axs = plt.subplots(1, 3, figsize=(16, 5))
for a_, t in zip(axs, TYPES):
    C = matrice_confusion(res[(t, "euclidean")]["lignes"], classes)
    a_.imshow(C, cmap="Blues"); a_.set_title(f"Top-1 : {t}")
    a_.set_xticks(range(len(classes))); a_.set_xticklabels(classes, rotation=60, fontsize=8)
    a_.set_yticks(range(len(classes))); a_.set_yticklabels(classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if C[i, j]:
                a_.text(j, i, C[i, j], ha="center", va="center", fontsize=7, color="white" if C[i, j] > C.max() / 2 else "black")
plt.tight_layout(); plt.savefig(os.path.join(SORTIE, "confusion.png"), dpi=130); plt.close()
print(f"\nFichiers enregistrés dans : {SORTIE}")
