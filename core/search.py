"""
Étape 6 — Recherche d'images similaires.

    rechercher(idx, requete, type_vecteur, distance, k)

  requete        : nom d'une image de la base ("apple-1.jpg"), chemin d'une image,
                   ou masque / image niveaux de gris (numpy)
  type_vecteur   : "forme" | "squelette" | "concat"
  distance       : "euclidean" | "l1" | "cosine"
"""
import os
import numpy as np
from . import preprocess as PP
from .index import TYPES

DISTANCES = ["euclidean", "l1", "cosine"]


def calculer_distances(M, q, distance="euclidean"):
    """Distance entre le vecteur requête q (dim,) et chaque ligne de M (N, dim)."""
    if distance == "euclidean":
        return np.sqrt(((M - q) ** 2).sum(axis=1))
    if distance == "l1":
        return np.abs(M - q).sum(axis=1)
    if distance == "cosine":
        num = M @ q
        den = np.linalg.norm(M, axis=1) * np.linalg.norm(q) + 1e-12
        return 1.0 - num / den
    raise ValueError(f"distance inconnue : {distance} (attendu : {DISTANCES})")


def _resoudre_requete(idx, requete, type_vecteur):
    """Retourne (vecteur, nom_dans_la_base ou None, classe ou None, masque ou None)."""
    # 1) image déjà dans la base (par son nom)
    if isinstance(requete, str):
        nom = os.path.basename(requete)
        if nom in idx.noms:
            i = idx.noms.index(nom)
            return idx.matrice(type_vecteur)[i], nom, idx.classes[i], None
        # 2) image externe (chemin)
        masque = PP.pretraiter(requete)
        classe = PP.classe_de(requete)
        classe = classe if classe in set(idx.classes) else None
        return idx.vecteur_requete(masque, type_vecteur), None, classe, masque
    # 3) tableau numpy (niveaux de gris ou masque)
    masque = PP.pretraiter(requete)
    return idx.vecteur_requete(masque, type_vecteur), None, None, masque


def rechercher(idx, requete, type_vecteur="concat", distance="euclidean", k=10, classe_requete=None):
    """Retourne (infos_requete, resultats). Si la requête est dans la base, elle est exclue des résultats.
    classe_requete : classe connue d'une requête externe (facultatif, sert à marquer les résultats pertinents)."""
    if type_vecteur not in TYPES:
        raise ValueError(f"type inconnu : {type_vecteur} (attendu : {TYPES})")
    q, nom_q, classe_q, masque = _resoudre_requete(idx, requete, type_vecteur)
    if nom_q is None and classe_requete is not None:
        classe_q = classe_requete
    M = idx.matrice(type_vecteur)
    d = calculer_distances(M, q, distance)
    if nom_q is not None:
        d[idx.noms.index(nom_q)] = np.inf
    ordre = np.argsort(d)[:k]
    resultats = [{
        "rang": r + 1,
        "nom": idx.noms[i],
        "classe": idx.classes[i],
        "distance": float(d[i]),
        "pertinent": (classe_q is not None and idx.classes[i] == classe_q),
    } for r, i in enumerate(ordre)]
    infos = {"nom": nom_q, "classe": classe_q, "masque": masque,
             "type_vecteur": type_vecteur, "distance": distance, "k": k}
    return infos, resultats


def precision_a_k(resultats):
    if not resultats:
        return 0.0
    return sum(r["pertinent"] for r in resultats) / len(resultats)
