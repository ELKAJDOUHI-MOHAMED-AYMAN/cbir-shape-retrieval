"""
Étape 7 — Évaluation du système (protocole leave-one-out).

Chaque image de la base sert tour à tour de requête ; elle est exclue de la liste de résultats.
Une image est "pertinente" si elle appartient à la même classe que la requête (classe = préfixe du nom).
La classe 'car' (1 seule image) ne peut pas servir de requête (aucune image pertinente) ;
son image reste cependant dans la base comme distracteur.

Métriques :
  P@5, P@10   : précision parmi les 5 / 10 premiers résultats
  R@10        : rappel parmi les 10 premiers résultats (pertinents retrouvés / pertinents existants)
  R-prec      : précision aux R premiers résultats (R = nombre d'images pertinentes)
  Top-1       : le premier résultat est-il de la bonne classe ?
  AP / mAP    : précision moyenne (Average Precision), moyennée sur toutes les requêtes
  Bullseye    : % d'images de la bonne classe parmi les 2*n premiers résultats (n = taille de la classe),
                l'image requête comptée comme retrouvée (score standard MPEG-7)
"""
import numpy as np
from .search import calculer_distances, DISTANCES
from .index import TYPES


def _matrice_distances(M, distance):
    return np.array([calculer_distances(M, M[i], distance) for i in range(len(M))])


def evaluer_matrice(M, classes, distance="euclidean", k_list=(5, 10)):
    classes = np.array(classes)
    N = len(classes)
    D = _matrice_distances(M, distance)
    np.fill_diagonal(D, np.inf)
    effectifs = {c: int((classes == c).sum()) for c in set(classes)}

    lignes = []
    for i in range(N):
        n_c = effectifs[classes[i]]
        n_rel = n_c - 1
        if n_rel < 1:
            continue                                            # classe à 1 image : pas de requête
        ordre = np.argsort(D[i], kind="stable")[:-1]            # on retire l'image elle-même (dernière, d = inf)
        rel = (classes[ordre] == classes[i]).astype(float)
        cum = np.cumsum(rel)
        prec = cum / np.arange(1, len(rel) + 1)
        r = {
            "i": i, "classe": classes[i],
            "AP": float((prec * rel).sum() / n_rel),
            "top1": float(rel[0]),
            "R-prec": float(rel[:n_rel].mean()),
            "bullseye": float((1 + rel[:2 * n_c - 1].sum()) / n_c),
            "predite": classes[ordre[0]],
        }
        for k in k_list:
            r[f"P@{k}"] = float(rel[:k].mean())
            r[f"R@{k}"] = float(rel[:k].sum() / n_rel)
        lignes.append(r)
    return lignes


def resume(lignes):
    cles = [c for c in lignes[0] if c not in ("i", "classe", "predite")]
    out = {c: float(np.mean([l[c] for l in lignes])) for c in cles}
    out["mAP"] = out.pop("AP")
    return out


def par_classe(lignes):
    classes = sorted(set(l["classe"] for l in lignes))
    return {c: {"AP": float(np.mean([l["AP"] for l in lignes if l["classe"] == c])),
                "P@10": float(np.mean([l["P@10"] for l in lignes if l["classe"] == c])),
                "bullseye": float(np.mean([l["bullseye"] for l in lignes if l["classe"] == c]))}
            for c in classes}


def matrice_confusion(lignes, classes_ordre):
    pos = {c: j for j, c in enumerate(classes_ordre)}
    C = np.zeros((len(classes_ordre),) * 2, dtype=int)
    for l in lignes:
        C[pos[l["classe"]], pos[l["predite"]]] += 1
    return C


def evaluer_tout(idx):
    """Évalue les 3 types de vecteurs x 3 distances. Retourne un dict de résultats."""
    res = {}
    for t in TYPES:
        M = idx.matrice(t)
        for d in DISTANCES:
            lignes = evaluer_matrice(M, idx.classes, d)
            res[(t, d)] = {"resume": resume(lignes), "par_classe": par_classe(lignes), "lignes": lignes}
    return res


def evaluer_ponderation(idx, alphas=(0.0, 0.25, 0.5, 0.75, 1.0), distance="euclidean"):
    """Expérience : concat = [forme, alpha * squelette]. alpha=0 -> forme seule, alpha=1 -> concat simple."""
    F, S = idx.matrice("forme"), idx.matrice("squelette")
    return {a: resume(evaluer_matrice(np.hstack([F, a * S]), idx.classes, distance)) for a in alphas}
