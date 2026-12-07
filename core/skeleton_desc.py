"""
Étape 4 — Descripteurs calculés à partir du squelette (5 descripteurs).

  1. topologie   : nb d'extrémités, nb de jonctions, nb de branches        -> 3 valeurs
  2. rapports    : longueur du squelette / sqrt(aire), / périmètre, / taille -> 3 valeurs
  3. branches    : histogramme des longueurs des branches (fraction du total)-> 8 valeurs
  4. rayon       : statistiques du rayon local (axe médian)                  -> 5 valeurs
  5. dist_centre : histogramme des distances squelette -> centre de gravité  -> 12 valeurs

Entrée : masque binaire normalisé (forme = 255) produit par core.preprocess.pretraiter.
"""
import numpy as np
import cv2
from skimage.morphology import skeletonize

LONG_MIN_BRANCHE = 10     # branches terminales plus courtes (en pixels) = "barbules" supprimées
N_BINS_BRANCHES = 8
N_BINS_DIST = 12
_K8 = np.ones((3, 3), np.float32)
_K8[1, 1] = 0


# ----------------------------------------------------------------------------
# Squelette + analyse du graphe
# ----------------------------------------------------------------------------
def _voisins(sq):
    """Nombre de voisins (8-connexité) de chaque pixel du squelette."""
    return (cv2.filter2D(sq.astype(np.float32), -1, _K8, borderType=cv2.BORDER_CONSTANT)
            * sq).astype(np.int32)


def _jonctions(sq):
    """Masque des pixels de jonction (>= 3 voisins), dilaté pour fusionner les amas."""
    nb = _voisins(sq)
    j = ((nb >= 3) & (sq > 0)).astype(np.uint8)
    return cv2.dilate(j, np.ones((3, 3), np.uint8))


def elaguer(sq, lmin=LONG_MIN_BRANCHE, passes=2):
    """Supprime les petites branches terminales (artefacts dus aux irrégularités du contour)."""
    sq = sq.copy().astype(np.uint8)
    for _ in range(passes):
        J = _jonctions(sq)
        if J.sum() == 0:
            break
        seg = (sq > 0) & (J == 0)
        n, lab, st, _ = cv2.connectedComponentsWithStats(seg.astype(np.uint8), connectivity=8)
        ext = (_voisins(sq) == 1) & (sq > 0)
        modif = False
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < lmin and ext[lab == i].any():
                sq[lab == i] = 0
                modif = True
        if not modif:
            break
        sq = skeletonize(sq > 0).astype(np.uint8)       # recoller les jonctions
    return sq


def squelette(masque):
    """Squelette (0/1) élagué."""
    sq = skeletonize(masque > 0).astype(np.uint8)
    return elaguer(sq)


def analyse_graphe(sq):
    """Extrémités, jonctions, longueurs des branches."""
    nb = _voisins(sq)
    n_ext = int(((nb == 1) & (sq > 0)).sum())
    J = _jonctions(sq)
    n_jonc = int(cv2.connectedComponents(J, connectivity=8)[0] - 1)
    seg = ((sq > 0) & (J == 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(seg, connectivity=8)
    longueurs = st[1:, cv2.CC_STAT_AREA].astype(np.float64)
    if len(longueurs) == 0:
        longueurs = np.array([float(sq.sum())])
    return n_ext, n_jonc, longueurs


# ----------------------------------------------------------------------------
# Descripteurs
# ----------------------------------------------------------------------------
def d_topologie(n_ext, n_jonc, longueurs):
    return np.array([n_ext, n_jonc, len(longueurs)], dtype=np.float64)


def d_rapports(sq, masque, taille):
    L = float(sq.sum())
    aire = float((masque > 0).sum())
    cnts, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    per = max(cv2.arcLength(c, True) for c in cnts)
    return np.array([L / np.sqrt(aire), L / per, L / taille])


def d_branches(longueurs, bins=N_BINS_BRANCHES):
    frac = longueurs / longueurs.sum()
    h, _ = np.histogram(frac, bins=bins, range=(0, 1))
    return h / h.sum()


def d_rayon(sq, masque):
    dt = cv2.distanceTransform((masque > 0).astype(np.uint8), cv2.DIST_L2, 5)
    r = dt[sq > 0]
    echelle = np.sqrt(float((masque > 0).sum()))
    m, s, mx = r.mean(), r.std(), r.max()
    return np.array([m / echelle, s / echelle, mx / echelle, mx / (m + 1e-12), s / (m + 1e-12)])


def d_dist_centre(sq, masque, bins=N_BINS_DIST):
    ys, xs = np.nonzero(masque)
    cy, cx = ys.mean(), xs.mean()
    sy, sx = np.nonzero(sq)
    d = np.hypot(sx - cx, sy - cy) / np.sqrt(float((masque > 0).sum()))
    h, _ = np.histogram(np.clip(d, 0, 2), bins=bins, range=(0, 2))
    return h / h.sum()


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
NOMS = ["topologie", "rapports", "branches", "rayon", "dist_centre"]


def descripteurs_squelette(masque):
    sq = squelette(masque)
    n_ext, n_jonc, long = analyse_graphe(sq)
    return {
        "topologie": d_topologie(n_ext, n_jonc, long),
        "rapports": d_rapports(sq, masque, masque.shape[0]),
        "branches": d_branches(long),
        "rayon": d_rayon(sq, masque),
        "dist_centre": d_dist_centre(sq, masque),
    }


def vecteur_squelette(masque):
    d = descripteurs_squelette(masque)
    return np.concatenate([d[n] for n in NOMS])
