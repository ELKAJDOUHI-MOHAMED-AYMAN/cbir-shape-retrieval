"""
Étape 5 — Indexation : construction des vecteurs de caractéristiques.

Pour chaque image on calcule les descripteurs bruts (5 de forme + 5 de squelette),
on les normalise (z-score calculé sur la base), puis on assemble 3 types de vecteurs :

    forme      : concaténation des 5 descripteurs de forme/contour
    squelette  : concaténation des 5 descripteurs de squelette
    concat     : forme + squelette

Pondération ("mode") :
    "dims"  : chaque dimension compte pour 1 (un descripteur à 19 dimensions pèse plus qu'un à 3)
    "blocs" : chaque descripteur pèse pareil (division par sqrt(dimension du descripteur))
"""
import os
import numpy as np
from . import preprocess as PP
from . import shape_desc as SH
from . import skeleton_desc as SK

TYPES = ["forme", "squelette", "concat"]
CLES_FORME = [f"forme/{n}" for n in SH.NOMS]
CLES_SQUEL = [f"squelette/{n}" for n in SK.NOMS]
CLES = CLES_FORME + CLES_SQUEL


def descripteurs_bruts(masque):
    """Dict {'forme/hu': vecteur, ..., 'squelette/rayon': vecteur, ...} pour un masque normalisé."""
    d = {}
    for n, v in SH.descripteurs_forme(masque).items():
        d[f"forme/{n}"] = v
    for n, v in SK.descripteurs_squelette(masque).items():
        d[f"squelette/{n}"] = v
    return d


class Index:
    def __init__(self, noms, classes, brut, mu=None, sigma=None, mode="dims"):
        self.noms = list(noms)
        self.classes = list(classes)
        self.brut = brut                      # dict clé -> matrice (N, dim)
        self.mu = mu if mu is not None else {k: v.mean(0) for k, v in brut.items()}
        if sigma is None:
            sigma = {}
            for k, v in brut.items():
                s = v.std(0)
                sigma[k] = np.where(s < 1e-9, 1.0, s)      # évite la division par ~0
        self.sigma = sigma
        self.mode = mode

    # ---- assemblage ------------------------------------------------------
    def _bloc(self, cle, X):
        Z = (X - self.mu[cle]) / self.sigma[cle]
        if self.mode == "blocs":
            Z = Z / np.sqrt(Z.shape[-1])
        return Z

    def assembler(self, brut, type_vecteur):
        """brut : dict clé -> matrice (n, dim) ou vecteur (dim,). Retourne la matrice du type voulu."""
        if type_vecteur == "forme":
            cles = CLES_FORME
        elif type_vecteur == "squelette":
            cles = CLES_SQUEL
        elif type_vecteur == "concat":
            cles = CLES
        else:
            raise ValueError(f"type inconnu : {type_vecteur} (attendu : {TYPES})")
        return np.concatenate([self._bloc(k, np.atleast_2d(brut[k])) for k in cles], axis=1)

    def matrice(self, type_vecteur):
        """Vecteurs de toute la base pour un type donné."""
        return self.assembler(self.brut, type_vecteur)

    def vecteur_requete(self, masque, type_vecteur):
        """Vecteur d'une image requête (masque déjà prétraité)."""
        return self.assembler(descripteurs_bruts(masque), type_vecteur)[0]

    # ---- sauvegarde ------------------------------------------------------
    def sauvegarder(self, chemin):
        os.makedirs(os.path.dirname(os.path.abspath(chemin)), exist_ok=True)
        data = {"noms": np.array(self.noms), "classes": np.array(self.classes)}
        for k in self.brut:
            data["brut|" + k] = self.brut[k]
            data["mu|" + k] = self.mu[k]
            data["sigma|" + k] = self.sigma[k]
        np.savez_compressed(chemin, **data)

    @staticmethod
    def charger(chemin, mode="dims"):
        z = np.load(chemin, allow_pickle=False)
        brut = {k[5:]: z[k] for k in z.files if k.startswith("brut|")}
        mu = {k[3:]: z[k] for k in z.files if k.startswith("mu|")}
        sigma = {k[6:]: z[k] for k in z.files if k.startswith("sigma|")}
        return Index(z["noms"].tolist(), z["classes"].tolist(), brut, mu, sigma, mode)


def construire_index(dossier, chemin_sortie=None, mode="dims", verbose=True):
    fichiers = PP.lister_images(dossier)
    noms, classes = [], []
    listes = {k: [] for k in CLES}
    for i, f in enumerate(fichiers, 1):
        m = PP.pretraiter(f)
        d = descripteurs_bruts(m)
        for k in CLES:
            listes[k].append(d[k])
        noms.append(os.path.basename(f))
        classes.append(PP.classe_de(f))
        if verbose and (i % 30 == 0 or i == len(fichiers)):
            print(f"  [{i}/{len(fichiers)}] images indexées")
    brut = {k: np.array(v, dtype=np.float64) for k, v in listes.items()}
    idx = Index(noms, classes, brut, mode=mode)
    if chemin_sortie:
        idx.sauvegarder(chemin_sortie)
    return idx
