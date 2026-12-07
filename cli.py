"""
Interface terminal.

Exemples :
  python cli.py --requete apple-1.jpg --vecteur concat --distance euclidean --k 10
  python cli.py --requete data/Formes/bat-3.jpg --vecteur squelette --distance l1 --k 5
  python cli.py --requete mon_image.png --vecteur forme --montage
  python cli.py --liste-classes
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cv2
from collections import Counter
from core.index import Index, construire_index, TYPES
from core.search import rechercher, precision_a_k, DISTANCES

BASE = os.path.dirname(os.path.abspath(__file__))
DOSSIER = os.path.join(BASE, "data", "Formes")
FICHIER_INDEX = os.path.join(BASE, "data", "features.npz")


def charger_index():
    if not os.path.exists(FICHIER_INDEX):
        print("Index absent : construction ...")
        return construire_index(DOSSIER, FICHIER_INDEX)
    return Index.charger(FICHIER_INDEX)


def montage(idx, infos, resultats, chemin_requete, sortie, taille=160):
    def vignette(img, legende, couleur):
        img = cv2.resize(img, (taille, taille))
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        cv2.rectangle(img, (0, 0), (taille - 1, taille - 1), couleur, 3)
        cv2.rectangle(img, (0, taille - 34), (taille, taille), (0, 0, 0), -1)
        for j, ligne in enumerate(legende):
            cv2.putText(img, ligne, (4, taille - 20 + 14 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        return img

    def lire(nom):
        g = cv2.imread(os.path.join(DOSSIER, nom), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape; c = taille / max(h, w)
        g = cv2.resize(g, (max(1, round(w * c)), max(1, round(h * c))))
        cadre = np.zeros((taille, taille), np.uint8)
        y0, x0 = (taille - g.shape[0]) // 2, (taille - g.shape[1]) // 2
        cadre[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g
        return cadre

    if infos["nom"]:
        img_q = lire(infos["nom"])
    else:
        img_q = cv2.imread(chemin_requete, cv2.IMREAD_GRAYSCALE)
    tuiles = [vignette(img_q, ["REQUETE", infos["classe"] or "?"], (255, 200, 0))]
    for r in resultats:
        ok = r["pertinent"]
        tuiles.append(vignette(lire(r["nom"]), [f"#{r['rang']} {r['classe']}", f"d={r['distance']:.2f}"],
                               (0, 200, 0) if ok else (0, 0, 220)))
    par_ligne = 6
    while len(tuiles) % par_ligne:
        tuiles.append(np.zeros_like(tuiles[0]))
    lignes = [np.hstack(tuiles[i:i + par_ligne]) for i in range(0, len(tuiles), par_ligne)]
    os.makedirs(os.path.dirname(sortie), exist_ok=True)
    cv2.imwrite(sortie, np.vstack(lignes))
    print(f"Montage enregistré : {sortie}")


def main():
    p = argparse.ArgumentParser(description="CBIR par descripteurs de forme / squelette")
    p.add_argument("--requete", help="nom d'une image de la base ou chemin d'une image")
    p.add_argument("--vecteur", choices=TYPES, default="concat")
    p.add_argument("--distance", choices=DISTANCES, default="euclidean")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--montage", action="store_true", help="enregistre une image des résultats dans outputs/")
    p.add_argument("--liste-classes", action="store_true")
    a = p.parse_args()

    idx = charger_index()
    if a.liste_classes:
        for c, n in sorted(Counter(idx.classes).items()):
            print(f"  {c:10s} {n}")
        return
    if not a.requete:
        p.error("--requete est obligatoire")

    chemin = a.requete
    if not os.path.exists(chemin) and os.path.exists(os.path.join(DOSSIER, chemin)):
        chemin = os.path.join(DOSSIER, chemin)
    if not os.path.exists(chemin) and os.path.basename(chemin) not in idx.noms:
        sys.exit(f"Image introuvable : {a.requete}")

    infos, res = rechercher(idx, chemin, a.vecteur, a.distance, a.k)
    print(f"\nRequête : {infos['nom'] or chemin}   (classe : {infos['classe'] or 'inconnue'})")
    print(f"Vecteur : {a.vecteur}   Distance : {a.distance}   k = {a.k}\n")
    print(f"{'Rang':>4}  {'Image':<16}{'Classe':<10}{'Distance':>9}  Pertinent")
    for r in res:
        marque = "oui" if r["pertinent"] else ("non" if infos["classe"] else "-")
        print(f"{r['rang']:>4}  {r['nom']:<16}{r['classe']:<10}{r['distance']:>9.3f}  {marque}")
    if infos["classe"]:
        print(f"\nPrécision@{a.k} = {precision_a_k(res):.2f}")
    if a.montage:
        nom = (infos["nom"] or os.path.basename(chemin)).rsplit(".", 1)[0]
        montage(idx, infos, res, chemin, os.path.join(BASE, "outputs", f"recherche_{nom}_{a.vecteur}.png"))


if __name__ == "__main__":
    main()
