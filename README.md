# PisteVision

Détection en temps réel de débris (FOD, *Foreign Object Debris*) sur les pistes d'aéroport, par vision par ordinateur.
Projet AI4Youth Lomé 2026 — ALEDI Fidèle · KONOU Luc · SADJINA Christ · ZEGUE Necho Edith.

Les caméras de piste sont analysées en continu par un modèle YOLOv8 fine-tuné sur le jeu de données FOD-A. Un objet resté immobile plusieurs secondes déclenche une alerte, qu'un agent confirme ou rejette depuis le tableau de bord.

## Architecture

```
 CAPTEURS (piste, 24 h/24)        STATION AU SOL (locale, sans internet)                 EXPLOITATION
 ┌──────────────────────┐   RTSP / HTTP   ┌───────────────────────────────────────┐   HTTP + SSE  ┌──────────────────┐
 │ Caméras visibles     │ ──────────────► │ 1. Lecteur de flux (OpenCV)           │ ────────────► │ Tableau de bord  │
 │ Caméra thermique (V2)│                 │    garde seulement la dernière image  │               │ web (téléphone,  │
 │ Drone : levée de     │ ── photo ─────► │ 2. Détecteur YOLOv8n (ONNX Runtime,   │               │ tablette, PC)    │
 │ doute (V2)           │   POST /detect  │    CPU) — option tuiles petits objets │ ◄──────────── │ Agent : confirme │
 └──────────────────────┘                 │ 3. Confirmation temporelle (immobile  │  PATCH alerte │ / rejette        │
                                          │    ≥ 2 s, ignore avions et véhicules) │               └──────────────────┘
                                          │ 4. Registre SQLite + captures JPEG    │
                                          │ 5. API FastAPI + diffusion temps réel │
                                          └───────────────────────────────────────┘
 ENTRAÎNEMENT (hors ligne) : FOD-A (33 793 images) → prepare_fod.py (découpage sans fuite) → notebook (Ultralytics, GPU) → best.pt → export ONNX → models/
```

| Couche | Technologie | Pourquoi |
|---|---|---|
| Capteurs | Caméras IP RTSP/HTTP (démo : téléphone Android avec l'appli *IP Webcam*) | Standard des caméras de surveillance ; toute source OpenCV est acceptée |
| IA | YOLOv8n fine-tuné, exporté en ONNX, exécuté par ONNX Runtime sur CPU | Détecteur en une seule passe, assez rapide pour le temps réel sans GPU |
| Back-end | Python, FastAPI, threads par caméra | API typée, documentation automatique (`/docs`), diffusion SSE |
| Données | SQLite (alertes, journal), fichiers JPEG (captures) | Un seul fichier, aucun serveur à administrer, fonctionne hors ligne |
| Interface | HTML/CSS/JavaScript sans framework, servi par FastAPI | S'ouvre sur n'importe quel navigateur du réseau local |
| Entraînement | Ultralytics, PyTorch, notebook Jupyter/Colab | Pipeline reproductible, courbes et métriques générées |

### API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/health` | État de la station, modèle, capteurs en ligne |
| GET / POST / DELETE | `/api/cameras` | Lister, connecter, retirer un capteur |
| GET | `/api/cameras/{id}/stream.mjpg` | Flux annoté en direct |
| GET | `/api/alerts`, `/api/alerts.csv` | Registre des alertes, export |
| PATCH | `/api/alerts/{id}` | Décision de l'agent : `confirme`, `faux_positif`, `traite`, `a_verifier` |
| GET | `/api/stream` | Événements temps réel (Server-Sent Events) |
| POST | `/api/detect` | Analyse ponctuelle d'une image (photo de drone ou d'agent) |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

Le modèle entraîné doit se trouver dans `models/pistevision_yolov8n.onnx` (produit par le notebook, section 9).

## Lancer la station

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --timeout-graceful-shutdown 2
```

Ouvrir http://localhost:8000, puis **Capteurs → Ajouter un capteur** :

- **Téléphone Android** : installer *IP Webcam*, appuyer sur « Démarrer le serveur », puis saisir l'adresse affichée suivie de `/video` (exemple : `http://192.168.1.20:8080/video`). Le téléphone et le PC doivent être sur le même Wi-Fi.
- **Webcam du PC** : source `0`.
- **Fichier de test** : chemin d'une vidéo, lue en boucle comme un flux continu (`python tools/make_test_video.py` en fabrique une à partir du jeu de test).

Réglages par variables d'environnement : `PV_MODEL`, `PV_CONF` (seuil, 0,35), `PV_FPS` (analyses par seconde et par caméra, 4), `PV_CONFIRM_S` (durée d'immobilité avant alerte, 2 s).

## Reproduire l'entraînement

```bash
pip install -r requirements-train.txt
python data/prepare_fod.py --voc <chemin>/VOC2007 --out datasets/fod_yolo
jupyter notebook notebooks/PisteVision_YOLOv8_FOD.ipynb
```

Données : [FOD-A](https://github.com/FOD-UNOmaha/FOD-data) (Munyer et al., 2021), version Pascal VOC v2.1, à télécharger depuis le dépôt officiel. Les images ne sont pas redistribuées ici.

**Découpage** : FOD-A est extrait de vidéos, et le découpage officiel est aléatoire image par image. Environ 94 % des images de test y ont une image voisine quasi identique dans l'entraînement (mesuré dans le notebook, section 3). `prepare_fod.py` reconstitue les 117 séquences vidéo et découpe chaque séquence en blocs contigus (70 / 15 / 15), avec des images tampon supprimées entre les blocs.

## Fait / à venir

| Fait (prototype) | À venir |
|---|---|
| Modèle YOLOv8n fine-tuné et évalué (global, par classe, nuit, pluie, petits objets) | Comparaison avec RT-DETR |
| Analyse en temps réel de plusieurs caméras, confirmation temporelle | Caméra thermique pour la nuit |
| Alertes, validation humaine, journal, export CSV | Position réelle sur la piste (caméra calibrée) |
| Surveillance de l'état des capteurs, reconnexion automatique | Tests sur une vraie piste, avec autorisation |
| Fonctionnement 100 % local, sans internet | Notifications vers un canal validé par l'exploitant |

**Ce prototype de recherche n'est pas un système certifié.** Aucune intervention ne doit être déclenchée sans vérification humaine et sans respect des procédures de l'aéroport.
