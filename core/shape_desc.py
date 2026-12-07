"""
Étape 3 — Descripteurs de forme / contour (5 descripteurs).

  1. hu          : 7 moments invariants de Hu (log)                     -> 7 valeurs
  2. fourier     : descripteurs de Fourier du contour (modules normalisés) -> 19 valeurs
  3. geometrie   : circularité, rapport d'aspect, solidité, extension,
                   excentricité, convexité                               -> 6 valeurs
  4. signature   : histogramme de la distance contour-centre (normalisée)  -> 16 valeurs
  5. courbure    : histogramme de la courbure du contour                   -> 12 valeurs

Entrée : masque binaire normalisé (forme = 255) produit par core.preprocess.pretraiter.
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d

N_POINTS = 256        # nombre de points après rééchantillonnage du contour
K_FOURIER = 10        # nombre de fréquences conservées (de chaque côté)
N_BINS_SIG = 16
N_BINS_COURB = 12


# ----------------------------------------------------------------------------
# Outils : contour
# ----------------------------------------------------------------------------
def contour_principal(masque):
    """Contour externe le plus long (tableau (n, 2) de points x, y)."""
    cnts, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=lambda c: cv2.arcLength(c, True))
    return c[:, 0, :].astype(np.float64)


def reechantillonner(pts, n=N_POINTS):
    """Rééchantillonne le contour fermé en n points équidistants (abscisse curviligne)."""
    fermé = np.vstack([pts, pts[:1]])
    d = np.sqrt((np.diff(fermé, axis=0) ** 2).sum(1))
    s = np.concatenate([[0], np.cumsum(d)])
    cibles = np.linspace(0, s[-1], n, endpoint=False)
    x = np.interp(cibles, s, fermé[:, 0])
    y = np.interp(cibles, s, fermé[:, 1])
    return np.stack([x, y], axis=1), s[-1]       # points, périmètre


# ----------------------------------------------------------------------------
# 1. Moments de Hu
# ----------------------------------------------------------------------------
def d_hu(masque):
    hu = cv2.HuMoments(cv2.moments(masque, binaryImage=True)).ravel()
    # échelle logarithmique signée (les valeurs brutes varient sur de nombreux ordres de grandeur)
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)


# ----------------------------------------------------------------------------
# 2. Descripteurs de Fourier
# ----------------------------------------------------------------------------
def d_fourier(pts_resamp, K=K_FOURIER):
    z = pts_resamp[:, 0] + 1j * pts_resamp[:, 1]
    F = np.fft.fft(z - z.mean())          # retirer la moyenne  -> invariance à la translation
    mod = np.abs(F)                       # modules              -> invariance à la rotation et au point de départ
    mod = mod / (mod[1] + 1e-12)          # division par |F1|    -> invariance à l'échelle
    # F[1] vaut 1 par construction : on garde F[2..K] et F[-K..-1]
    return np.concatenate([mod[2:K + 1], mod[-K:]])


# ----------------------------------------------------------------------------
# 3. Descripteurs géométriques
# ----------------------------------------------------------------------------
def d_geometrie(masque, contour):
    aire = cv2.contourArea(contour.astype(np.float32))
    per = cv2.arcLength(contour.astype(np.float32), True)
    circularite = 4 * np.pi * aire / (per ** 2 + 1e-12)
    (_, _), (w, h), _ = cv2.minAreaRect(contour.astype(np.float32))
    aspect = min(w, h) / (max(w, h) + 1e-12)
    hull = cv2.convexHull(contour.astype(np.float32))
    aire_h = cv2.contourArea(hull)
    solidite = aire / (aire_h + 1e-12)
    convexite = cv2.arcLength(hull, True) / (per + 1e-12)
    x, y, bw, bh = cv2.boundingRect(contour.astype(np.float32))
    extension = aire / (bw * bh + 1e-12)
    m = cv2.moments(masque, binaryImage=True)
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    d = np.sqrt(4 * mu11 ** 2 + (mu20 - mu02) ** 2)
    l1, l2 = (mu20 + mu02 + d) / 2, (mu20 + mu02 - d) / 2
    excentricite = np.sqrt(max(0.0, 1 - l2 / (l1 + 1e-12)))
    return np.array([circularite, aspect, solidite, extension, excentricite, convexite])


# ----------------------------------------------------------------------------
# 4. Signature : distance au centre de gravité
# ----------------------------------------------------------------------------
def d_signature(pts_resamp, bins=N_BINS_SIG):
    c = pts_resamp.mean(axis=0)
    r = np.sqrt(((pts_resamp - c) ** 2).sum(1))
    r = r / (r.mean() + 1e-12)                      # invariance à l'échelle
    h, _ = np.histogram(r, bins=bins, range=(0, 3))  # invariance au point de départ et à la rotation
    return h / h.sum()


# ----------------------------------------------------------------------------
# 5. Histogramme de courbure
# ----------------------------------------------------------------------------
def d_courbure(pts_resamp, perimetre, bins=N_BINS_COURB, sigma=3):
    x = gaussian_filter1d(pts_resamp[:, 0], sigma, mode="wrap")
    y = gaussian_filter1d(pts_resamp[:, 1], sigma, mode="wrap")
    dx, dy = np.gradient(x), np.gradient(y)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    k = (dx * ddy - dy * ddx) / ((dx ** 2 + dy ** 2) ** 1.5 + 1e-12)
    k = k * perimetre / (2 * np.pi)                 # normalisation : un cercle a une courbure = 1
    h, _ = np.histogram(np.clip(k, -3, 3), bins=bins, range=(-3, 3))
    return h / h.sum()


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
NOMS = ["hu", "fourier", "geometrie", "signature", "courbure"]


def descripteurs_forme(masque):
    """Retourne un dict {nom: vecteur} et le vecteur concaténé 'forme'."""
    contour = contour_principal(masque)
    pts, per = reechantillonner(contour)
    d = {
        "hu": d_hu(masque),
        "fourier": d_fourier(pts),
        "geometrie": d_geometrie(masque, contour),
        "signature": d_signature(pts),
        "courbure": d_courbure(pts, per),
    }
    return d


def vecteur_forme(masque):
    d = descripteurs_forme(masque)
    return np.concatenate([d[n] for n in NOMS])
