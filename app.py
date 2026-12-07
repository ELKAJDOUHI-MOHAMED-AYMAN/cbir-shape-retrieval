"""
Étape 8 — API Flask + service de l'interface web (dossier web/).

Lancer :   python app.py      puis ouvrir   http://127.0.0.1:5000

Routes :
  GET  /                    -> web/index.html
  GET  /img/<nom>           -> image originale de la base
  GET  /api/meta            -> vecteurs, distances, classes
  GET  /api/images          -> liste des images de la base
  GET  /api/preview?name=   -> masque / contour / squelette d'une image de la base (data URI PNG)
  POST /api/search          -> recherche (voir plus bas)
  GET  /api/evaluate        -> résultats d'évaluation (outputs/evaluation.json)
"""
import os, sys, json, base64
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cv2
from flask import Flask, jsonify, request, send_from_directory, abort

from core.index import Index, construire_index, TYPES
from core.search import rechercher, DISTANCES
from core import preprocess as PP
from core import skeleton_desc as SK

BASE = os.path.dirname(os.path.abspath(__file__))
DOSSIER = os.path.join(BASE, "data", "Formes")
FICHIER_INDEX = os.path.join(BASE, "data", "features.npz")
FICHIER_EVAL = os.path.join(BASE, "outputs", "evaluation.json")
WEB = os.path.join(BASE, "web")
K_MAX = 60

app = Flask(__name__, static_folder=WEB, static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024        # 8 Mo max par upload

IDX = Index.charger(FICHIER_INDEX) if os.path.exists(FICHIER_INDEX) else construire_index(DOSSIER, FICHIER_INDEX)
CLASSES_CONNUES = set(IDX.classes)


# ----------------------------------------------------------------------------
# Utilitaires
# ----------------------------------------------------------------------------
def erreur(message, code=400):
    return jsonify({"error": message}), code


def data_uri(img):
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def apercu(masque):
    """Trois images 256x256 : masque binaire, contour (vert), squelette (rouge) sur la forme."""
    m = masque
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = cv2.cvtColor((m * 0.25).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour, cnts, -1, (0, 220, 0), 2)
    sq = SK.squelette(m)
    squel = cv2.cvtColor((m * 0.25).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    squel[cv2.dilate(sq, np.ones((2, 2), np.uint8)) > 0] = (0, 0, 255)
    return {"mask": data_uri(m), "contour": data_uri(contour), "skeleton": data_uri(squel)}


def precision_ap(resultats_complets, classe_q, k):
    """P@k et AP à partir du classement complet (liste de dicts avec 'pertinent')."""
    if classe_q is None:
        return None
    rel = np.array([r["pertinent"] for r in resultats_complets], dtype=float)
    n_rel = rel.sum()
    if n_rel == 0:
        return None
    prec = np.cumsum(rel) / np.arange(1, len(rel) + 1)
    return {"precision_at_k": round(float(rel[:k].mean()), 4),
            "average_precision": round(float((prec * rel).sum() / n_rel), 4)}


def decoder_gris(octets):
    """Décode une image téléversée en niveaux de gris.

    PNG avec canal alpha : si la transparence délimite bien un objet (une partie des pixels est
    transparente et une autre opaque), l'alpha EST la silhouette (forme blanche sur fond noir),
    quelle que soit la couleur de la forme. Sinon (alpha entièrement opaque) on ignore l'alpha.
    """
    img = cv2.imdecode(np.frombuffer(octets, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype != np.uint8:                                   # images 16 bits
        img = (img.astype(np.float32) / 257.0).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[..., 3]
        if alpha.min() < 128 and alpha.max() >= 128:             # transparence utile -> silhouette
            return np.where(alpha >= 128, 255, 0).astype(np.uint8)
        img = img[..., :3]
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def lire_int(valeur, defaut, mini, maxi):
    try:
        return max(mini, min(maxi, int(valeur)))
    except (TypeError, ValueError):
        return defaut


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.route("/")
def accueil():
    if os.path.exists(os.path.join(WEB, "index.html")):
        return send_from_directory(WEB, "index.html")
    return ("<h3>API CBIR active.</h3><p>Le dossier <code>web/</code> ne contient pas encore "
            "<code>index.html</code>. Essayez <a href='/api/meta'>/api/meta</a>.</p>")


@app.route("/img/<path:nom>")
def image_base(nom):
    if nom not in IDX.noms:
        abort(404)
    return send_from_directory(DOSSIER, nom)


@app.route("/api/meta")
def meta():
    comptes = {}
    for c in IDX.classes:
        comptes[c] = comptes.get(c, 0) + 1
    return jsonify({"vectors": TYPES, "distances": DISTANCES, "n_images": len(IDX.noms),
                    "classes": [{"name": c, "count": n} for c, n in sorted(comptes.items())],
                    "k_max": K_MAX})


@app.route("/api/images")
def images():
    return jsonify({"images": [{"name": n, "class": c, "url": f"/img/{n}"}
                               for n, c in zip(IDX.noms, IDX.classes)]})


@app.route("/api/preview")
def preview():
    nom = request.args.get("name", "")
    if nom not in IDX.noms:
        return erreur("Image inconnue.", 404)
    return jsonify({"preview": apercu(PP.pretraiter(os.path.join(DOSSIER, nom)))})


@app.route("/api/search", methods=["POST"])
def search():
    """
    multipart/form-data :
      name     : nom d'une image de la base      (OU)
      file     : image envoyée par l'utilisateur
      vector   : forme | squelette | concat      (défaut concat)
      distance : euclidean | l1 | cosine         (défaut euclidean)
      k        : 1..60                           (défaut 10)
      class    : (facultatif, avec 'file') classe réelle de l'image téléversée ; sinon déduite du nom (bat-99.png)
    """
    vecteur = request.form.get("vector", "concat")
    distance = request.form.get("distance", "euclidean")
    k = lire_int(request.form.get("k"), 10, 1, K_MAX)
    if vecteur not in TYPES:
        return erreur(f"vector invalide (attendu : {TYPES})")
    if distance not in DISTANCES:
        return erreur(f"distance invalide (attendu : {DISTANCES})")

    nom = request.form.get("name")
    fichier = request.files.get("file")
    try:
        if nom:                                                    # --- requête = image de la base
            if nom not in IDX.noms:
                return erreur("Image inconnue dans la base.", 404)
            chemin = os.path.join(DOSSIER, nom)
            masque = PP.pretraiter(chemin)
            infos, complet = rechercher(IDX, nom, vecteur, distance, len(IDX.noms))
            requete = {"name": nom, "class": infos["classe"], "url": f"/img/{nom}"}
        elif fichier:                                              # --- requête = image téléversée
            gris = decoder_gris(fichier.read())
            if gris is None:
                return erreur("Fichier image illisible (formats acceptés : jpg, png, bmp, tif).", 415)
            if (gris > 127).sum() == 0 and (gris <= 127).sum() == 0:
                return erreur("Image vide.", 422)
            masque = PP.pretraiter(gris)
            hint = request.form.get("class") or PP.classe_de(fichier.filename or "")
            hint = hint if hint in CLASSES_CONNUES else None      # classe fournie (liste) ou devinée du nom, si elle existe
            infos, complet = rechercher(IDX, gris, vecteur, distance, len(IDX.noms), classe_requete=hint)
            requete = {"name": None, "class": hint, "url": None}
        else:
            return erreur("Fournir 'name' (image de la base) ou 'file' (image téléversée).")
    except Exception as e:                                         # forme introuvable, etc.
        return erreur(f"Traitement impossible : {e}", 422)

    resultats = [{"rank": r["rang"], "name": r["nom"], "class": r["classe"], "url": f"/img/{r['nom']}",
                  "distance": round(r["distance"], 4),
                  "relevant": (r["pertinent"] if requete["class"] else None)} for r in complet[:k]]
    return jsonify({"query": requete,
                    "settings": {"vector": vecteur, "distance": distance, "k": k},
                    "preview": apercu(masque),
                    "results": resultats,
                    "metrics": precision_ap(complet, requete["class"], k)})


@app.route("/api/evaluate")
def evaluate():
    if not os.path.exists(FICHIER_EVAL):
        return erreur("Évaluation absente : exécutez  python evaluate_all.py", 503)
    with open(FICHIER_EVAL, encoding="utf-8") as f:
        return jsonify(json.load(f))


if __name__ == "__main__":
    print("Serveur : http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)