"""Montre avant / après prétraitement pour quelques images (sauvegarde outputs/preprocess_demo.png)."""
import os, cv2, numpy as np
from core.preprocess import lister_images, pretraiter

BASE = os.path.dirname(__file__)
fs = lister_images(os.path.join(BASE, "data", "Formes"))
sel = fs[::15][:12]                      # 12 images réparties dans la base
haut, bas = [], []
for f in sel:
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    h, w = g.shape; c = 200 / max(h, w)  # aperçu en gardant les proportions
    g = cv2.resize(g, (round(w * c), round(h * c)))
    cadre = np.zeros((200, 200), np.uint8)
    cadre[:g.shape[0], :g.shape[1]] = g
    haut.append(cadre)
    bas.append(cv2.resize(pretraiter(f), (200, 200)))
os.makedirs(os.path.join(BASE, "outputs"), exist_ok=True)
out = os.path.join(BASE, "outputs", "preprocess_demo.png")
cv2.imwrite(out, np.vstack([np.hstack(haut), np.hstack(bas)]))
print("Image enregistrée :", out)
