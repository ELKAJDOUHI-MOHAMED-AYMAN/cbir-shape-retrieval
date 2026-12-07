"""Vérification de la base : nombre d'images, classes, taille, lecture correcte."""
import os, re, glob
from collections import Counter
import cv2

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "Formes")

def classe_de(nom):
    # "apple-1.jpg" -> "apple" ; "chopper-07.jpg" -> "chopper"
    return re.sub(r"-\d+\.\w+$", "", nom)

def main():
    fichiers = sorted(glob.glob(os.path.join(DATA_DIR, "*.jpg")))
    print(f"Nombre d'images : {len(fichiers)}")
    classes = Counter(classe_de(os.path.basename(f)) for f in fichiers)
    for c, n in sorted(classes.items()):
        print(f"  {c:10s} : {n}")
    erreurs = 0
    tailles = set()
    for f in fichiers:
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("  ! illisible :", f); erreurs += 1
        else:
            tailles.add(img.shape)
    print("Tailles rencontrées :", tailles)
    print("Erreurs de lecture :", erreurs)

if __name__ == "__main__":
    main()
