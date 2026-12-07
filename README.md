# CBIR · Shape-Based Image Retrieval

A **Content-Based Image Retrieval (CBIR)** system that finds similar images using **shape information only**. It is evaluated on a database of **180 binary silhouettes** split into **10 classes**.

Each image goes through preprocessing, then **contour descriptors** and **skeleton descriptors** are extracted. Images are compared with three distance measures, and the whole system is evaluated with a leave-one-out protocol. You can use it from the **terminal** or through a **web interface** powered by a Flask API.

> Academic project for the module *Multimedia Mining and Indexing*, Master IASD (Intelligence Artificielle et Sciences des Données), Faculté des Sciences et Techniques de Tanger, Université Abdelmalek Essaadi, 2026–2027.
> Supervised by Pr. M'hamed AIT KBIR. The full report (in French) is available in the [`Rapport/`](Rapport) folder.

---

## Table of contents

- [Screenshots](#screenshots)
- [Features](#features)
- [How it works](#how-it-works)
- [Results](#results)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Running the web platform](#running-the-web-platform)
- [Command-line interface](#command-line-interface)
- [REST API](#rest-api)
- [Limitations and future work](#limitations-and-future-work)
- [Author](#author)

---

## Screenshots

### Search with an uploaded image

Upload your own silhouette (optionally give its true class) and the interface shows the full pipeline: original image, binary mask, contour and skeleton, followed by the retrieval metrics (Precision@10, AP, relevant results).

![Search with an uploaded image](Screenshots/01_search_uploaded_image.png)

Below the pipeline, the closest images are displayed with a green check (relevant) or a red cross (not relevant) and their distance to the query. Here, 9 of the 10 results are bats, and the one wrong result is a carriage.

![Ranked results for the bat query](Screenshots/02_search_results_bat.png)

### Search with an image from the database

Pick any image of the database as the query. The query itself is excluded from the results. Here, `bird-3.jpg` with the *shape + skeleton* vector and the cosine distance returns 8 relevant results out of 10. Birds are the hardest class of the database.

![Query from the database (bird-3.jpg)](Screenshots/03_search_database_image_bird.png)

![Ranked results for bird-3.jpg](Screenshots/04_search_results_bird.png)

### Comparison of descriptors and distances

The **Comparaison** tab reads the evaluation results and shows the mAP of every vector and distance combination, and the AP per class.

![mAP per vector and distance](Screenshots/05_comparison_map.png)

It also shows the effect of the skeleton weight α on the concatenated vector.

![Effect of the skeleton weighting α](Screenshots/06_comparison_alpha_weighting.png)

### Image database browser

The **Base d'images** tab lets you browse the 180 images by class, filter by file name, and launch a search with a single click.

![Image database](Screenshots/07_image_database.png)

---

## Features

- **Preprocessing pipeline** : Gaussian smoothing, Otsu binarization, polarity check, morphological closing, main connected component and small-hole filling, then crop and normalization to 256 × 256.
- **Five contour descriptors (60 dimensions)** : Hu moments, Fourier descriptors, geometric descriptors, radial signature, curvature histogram.
- **Five skeleton descriptors (31 dimensions)** : topology, length ratios, branch-length histogram, local radius (medial axis transform), skeleton-to-centroid distances.
- **Three feature vectors** : shape (60), skeleton (31) and concatenation (91), normalized with a z-score.
- **Three distances** : Euclidean (L2), Manhattan (L1) and cosine.
- **Evaluation** : leave-one-out on 179 queries with P@k, R@k, R-precision, Top-1, mAP and bullseye score.
- **Two interfaces** : a command-line tool and a web application (search, comparison dashboard, database browser, dark and light themes, CSV export of results).
- **Upload support** : PNG with an alpha channel, 16-bit images, 8 MB size limit and clear error messages for unreadable or empty images.

---

## How it works

```
Offline (indexing)                       Online (search)
──────────────────                       ───────────────
Image  → preprocessing                   Query image → same preprocessing
       → 10 descriptors                              → 10 descriptors
       → z-score normalization                       → z-score (database statistics)
       → data/features.npz                           → distance to the 180 vectors
                                                     → top-k ranking
```

The code is split into independent modules inside the `core/` package: `preprocess`, `shape_desc`, `skeleton_desc`, `index`, `search` and `evaluate`.

| Vector | Composition | Dimensions |
|---|---|---|
| Shape / contour | Hu (7) + Fourier (19) + geometry (6) + radial signature (16) + curvature (12) | 60 |
| Skeleton | topology (3) + length ratios (3) + branches (8) + radius (5) + distance to centre (12) | 31 |
| Shape + skeleton | `[shape, skeleton]` | 91 |

---

## Results

Leave-one-out evaluation on **179 queries** (the *car* class has a single image, so it only acts as a distractor).

| Vector | Distance | mAP | P@10 | Top-1 | Bullseye |
|---|---|---|---|---|---|
| Shape | Euclidean | 0.856 | 0.918 | 0.972 | 0.902 |
| Shape | Manhattan | 0.876 | 0.928 | 0.978 | 0.926 |
| Shape | Cosine | 0.888 | 0.931 | 0.989 | 0.933 |
| Skeleton | Euclidean | 0.703 | 0.811 | 0.983 | 0.774 |
| Skeleton | Manhattan | 0.737 | 0.833 | 0.978 | 0.816 |
| Skeleton | Cosine | 0.759 | 0.836 | 0.967 | 0.843 |
| Shape + skeleton | Euclidean | 0.848 | 0.930 | 0.989 | 0.890 |
| Shape + skeleton | Manhattan | 0.886 | 0.937 | 0.994 | 0.931 |
| **Shape + skeleton** | **Cosine** | **0.909** | **0.953** | **1.000** | **0.952** |

Main takeaways:

- The **contour is more discriminative than the skeleton** on its own (mAP 0.888 against 0.759 with cosine).
- The **skeleton is complementary**: it helps on classes with strong appendages (bird, camel, chopper) and on the first neighbour.
- The **best configuration is shape + skeleton with the cosine distance**.
- The distance ranking is the same for all vectors: **cosine > Manhattan > Euclidean**.

---

## Project structure

```
cbir/
├── core/                  # Core library: preprocessing, descriptors, indexing, search, evaluation
├── data/                  # Image database and feature index (features.npz)
├── outputs/               # Evaluation outputs (tables, csv, json, png)
├── web/                   # Web interface (HTML / CSS / JS)
├── Rapport/               # Project report
├── Screenshots/           # Images used in this README
├── app.py                 # Flask server (REST API + web interface)
├── cli.py                 # Command-line interface
├── build_index.py         # Builds the feature index
├── evaluate_all.py        # Full leave-one-out evaluation
├── check_data.py          # Database check
├── demo_preprocess.py     # Preprocessing demo
├── test_shape_desc.py     # Tests for the shape descriptors
├── test_skeleton_desc.py  # Tests for the skeleton descriptors
└── requirements.txt       # Python dependencies
```

---

## Installation

**Requirements:** Python 3.9 or newer.

1. Clone the repository and move into the project folder:

   ```bash
   git clone https://github.com/ELKAJDOUHI-MOHAMED-AYMAN/cbir-shape-retrieval
   cd cbir
   ```

2. *(Optional but recommended)* Create a virtual environment:

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux / macOS
   source venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

> **Troubleshooting:** if you get a `ModuleNotFoundError: No module named '...'` error when running the project, install the missing module manually and run the command again:
>
> ```bash
> python -m pip install name_of_module
> ```

The project mainly relies on NumPy, OpenCV, scikit-image, SciPy and Flask.

---

## Running the web platform

Start the server:

```bash
python app.py
```

Then open your browser at:

**http://127.0.0.1:5000**

From the interface you can:

1. **Recherche (Search)**: choose a database image or upload your own, select the vector (shape, skeleton or shape + skeleton), the distance (Euclidean, Manhattan or cosine) and the number of results *k*, then click **Rechercher**.
2. **Comparaison (Comparison)**: see the evaluation results (best configuration, mAP per vector and distance, AP per class, effect of the skeleton weight α).
3. **Base d'images (Image database)**: browse the 180 images by class and start a search by clicking an image.

> The interface is in French. If you change the database or the descriptors, rebuild the index and the evaluation first (see below).

---

## Command-line interface

```bash
# Search with an image of the database (vector: forme / squelette / concat)
python cli.py --requete bat-3.jpg --vecteur concat --distance cosine --k 10

# Search with an external image and save a visual montage
python cli.py --requete mon_image.png --vecteur forme --montage

# List the classes of the database
python cli.py --liste-classes

# Build the feature index (data/features.npz)
python build_index.py

# Run the full evaluation (tables, csv, json, png)
python evaluate_all.py
```

---

## REST API

The web interface is served by a Flask API that uses the same modules as the command-line tool.

| Route | Description |
|---|---|
| `GET /api/meta` | Vector types, distances, classes and class sizes |
| `GET /api/images`, `GET /img/<name>` | List of database images and original image |
| `GET /api/preview?name=` | Mask, contour and skeleton of a database image |
| `POST /api/search` | Search (database or uploaded image, vector, distance, k). Returns results, previews and metrics (P@k, AP) |
| `GET /api/evaluate` | Evaluation results (tables, AP per class, weighting) |

---

## Limitations and future work

**Limitations**

- The database is small (180 images), so results should be validated on a larger one.
- The z-score statistics are computed on the whole database, query included.
- Hyperparameters (number of Fourier frequencies, histogram bins, smoothing, pruning threshold) were not optimized.
- The skeleton remains sensitive to segmentation defects, despite pruning.

**Ideas for improvement**

- Optimize hyperparameters and descriptor weights with cross-validation.
- Learn a distance metric (discriminant analysis, metric learning).
- Add richer descriptors (Zernike moments, shape contexts, multi-scale curvature).
- Compare skeletons with graph matching instead of statistics.
- Use an approximate index (trees, hashing) to scale to larger databases.

---

## Author

**Mohamed Ayman EL KAJDOUHI**
Master IASD, Faculté des Sciences et Techniques de Tanger, Université Abdelmalek Essaadi

Supervised by **Pr. M'hamed AIT KBIR**
