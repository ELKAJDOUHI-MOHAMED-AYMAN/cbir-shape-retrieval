"""Construit l'index (data/features.npz) et affiche un résumé."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from core.index import construire_index, Index, TYPES

BASE = os.path.dirname(os.path.abspath(__file__))
DOSSIER = os.path.join(BASE, "data", "Formes")
SORTIE = os.path.join(BASE, "data", "features.npz")

if __name__ == "__main__":
    t = time.time()
    print("Construction de l'index ...")
    idx = construire_index(DOSSIER, SORTIE)
    print(f"Terminé en {time.time() - t:.1f} s -> {SORTIE}\n")

    # Vérification : rechargement + dimensions
    idx2 = Index.charger(SORTIE)
    print(f"Images indexées : {len(idx2.noms)}   Classes : {len(set(idx2.classes))}")
    for t_ in TYPES:
        M = idx2.matrice(t_)
        print(f"  vecteur '{t_:9s}' : matrice {M.shape}  "
              f"moyenne {M.mean():+.3f}  écart-type {M.std():.3f}  NaN {np.isnan(M).sum()}")
