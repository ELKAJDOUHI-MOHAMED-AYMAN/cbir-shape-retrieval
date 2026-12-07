"""
Étape 2 — Prétraitements.

Chaîne : gris -> flou gaussien -> Otsu -> polarité (forme = blanc) ->
         fermeture -> plus grande composante -> suppression des petits trous ->
         recadrage (bounding box) -> redimensionnement à taille fixe.
"""
import os, re, glob
import numpy as np
import cv2

TAILLE = 256          # côté de l'image normalisée (carré)
MARGE = 8             # marge (pixels) autour de la forme


def classe_de(nom):
    """'apple-1.jpg' -> 'apple'."""
    return re.sub(r"-\d+\.\w+$", "", os.path.basename(nom))


def lister_images(dossier):
    return sorted(glob.glob(os.path.join(dossier, "*.jpg")))


def binariser(gris):
    """Flou léger + seuil d'Otsu, puis polarité : la forme est toujours à 255."""
    flou = cv2.GaussianBlur(gris, (3, 3), 0)
    _, bw = cv2.threshold(flou, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Polarité : si le pourtour de l'image est majoritairement blanc, le fond est blanc -> inverser
    bord = np.concatenate([bw[0, :], bw[-1, :], bw[:, 0], bw[:, -1]])
    if np.median(bord) > 127:
        bw = 255 - bw
    return bw


def nettoyer(bw):
    """Fermeture, plus grande composante connexe, bouchage des petits trous."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 1:
        return bw
    plus_grande = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    masque = ((lab == plus_grande) * 255).astype(np.uint8)
    aire = int((masque > 0).sum())
    # Boucher les petits trous (trous internes d'aire < 0.2 % de la forme, min 20 px)
    seuil = max(20, int(0.002 * aire))
    contours, hier = cv2.findContours(masque, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        for c, h in zip(contours, hier[0]):
            if h[3] != -1 and cv2.contourArea(c) < seuil:   # h[3] != -1 : contour interne (trou)
                cv2.drawContours(masque, [c], -1, 255, thickness=cv2.FILLED)
    return masque


def normaliser(bw, taille=TAILLE, marge=MARGE):
    """Recadre sur la boîte englobante puis redimensionne en gardant les proportions."""
    ys, xs = np.where(bw > 0)
    rec = bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = rec.shape
    cote = taille - 2 * marge
    echelle = cote / max(h, w)
    nh, nw = max(1, round(h * echelle)), max(1, round(w * echelle))
    rec = cv2.resize(rec, (nw, nh), interpolation=cv2.INTER_AREA)
    rec = (rec > 127).astype(np.uint8) * 255
    out = np.zeros((taille, taille), np.uint8)
    y0, x0 = (taille - nh) // 2, (taille - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = rec
    return out


def pretraiter(chemin_ou_gris, taille=TAILLE):
    """Retourne le masque binaire normalisé (forme = 255, fond = 0)."""
    if isinstance(chemin_ou_gris, str):
        gris = cv2.imread(chemin_ou_gris, cv2.IMREAD_GRAYSCALE)
        if gris is None:
            raise FileNotFoundError(chemin_ou_gris)
    else:
        gris = chemin_ou_gris
    return normaliser(nettoyer(binariser(gris)), taille)
