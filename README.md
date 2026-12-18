# PisteVision

Détection en temps réel de débris (FOD, *Foreign Object Debris*) sur les pistes d'aéroport, par vision par ordinateur.
Projet AI4Youth Lomé 2026 — ALEDI Fidèle · KONOU Luc · SADJINA Christ · ZEGUE Necho Edith.

Une caméra 360° installée sur la camionnette d'inspection filme la piste pendant la ronde. Un modèle YOLOv8 adapté aux débris (jeu de données FOD-A) repère les objets, et l'agent reçoit une alerte avec la photo, sur le tableau de bord ou sur son téléphone. **L'agent décide toujours.** Le logiciel accepte aussi des caméras fixes, des vidéos importées et des photos de drone.

> **État : prototype, non certifié.** Il fonctionne avec une webcam, un téléphone, une caméra IP ou une vidéo. La caméra 360° embarquée et les essais sur une vraie piste font partie du pilote.

## Architecture

```
 CAPTEURS                       STATION (locale, sans internet)                 AGENTS
 ┌────────────────────────┐     ┌─────────────────────────────────────────┐     ┌────────────────────────┐
 │ Caméra 360° embarquée  │     │ 1. Lecture : dernière image seulement   │     │ Tableau de bord        │
 │   (pilote)             │ ──► │ 2. Détection : YOLOv8n, ONNX, sans GPU  │ ──► │ Page Agent (mobile)    │
 │ Caméra IP, webcam,     │     │ 3. Suivi : immobile 2 s ou plus         │     │                        │
 │   téléphone            │     │ 4. Alerte : base SQLite et photos JPEG  │ ◄── │ Décision : confirmé,   │
 │ Vidéo de ronde, photo  │     │ 5. API FastAPI et envoi en direct       │     │   retiré, faux positif │
 └────────────────────────┘     └─────────────────────────────────────────┘     └────────────────────────┘

 ENTRAÎNEMENT (hors ligne) : FOD-A (33 793 photos, dont 23 134 pour apprendre) → prepare_fod.py (découpage sans fuite)
   → notebook (Ultralytics, GPU) → best.pt → export ONNX → models/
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

Toutes les routes sauf `/api/login` et `/api/health` exigent une session (cookie `pv_session`).

| Méthode | Route | Rôle | Droit |
|---|---|---|---|
| POST | `/api/login`, `/api/logout` ; GET `/api/me` | Connexion, déconnexion, compte courant | — |
| GET / POST / DELETE | `/api/users` | Comptes (pas d'inscription libre) | administrateur |
| GET | `/api/health` | État de la station, modèle, capteurs en ligne | public |
| GET / POST / DELETE | `/api/cameras` | Lister, connecter, retirer un capteur | ajout / retrait : administrateur |
| POST | `/api/cameras/{id}/frame` | Image JPEG envoyée par un téléphone (page Caméra) | agent |
| POST | `/api/cameras/{id}/recaler` | Reprendre la référence « piste propre » | agent |
| GET | `/api/cameras/{id}/stream.mjpg` | Flux annoté en direct | connecté |
| GET | `/api/alerts`, `/api/alerts.csv` | Registre des alertes, export | connecté |
| POST | `/api/cameras/{id}/position` | Position GPS du véhicule | agent |
| POST | `/api/alerts/{id}/prendre` | « J'y vais » (page Agent) | agent |
| PATCH | `/api/alerts/{id}` | Décision signée : `confirme`, `faux_positif`, `traite`, `a_verifier` (+ nom donné à un objet inconnu) | agent |
| GET | `/api/apprentissage.zip` | File « à apprendre » au format YOLO (images brutes + étiquettes) | agent |
| GET | `/api/stats` | Alertes par niveau, fausses alertes par heure de surveillance | connecté |
| GET | `/api/stream` | Événements temps réel (Server-Sent Events) | connecté |
| POST | `/api/detect` | Analyse ponctuelle d'une image (photo de drone ou d'agent) | agent |

### Comptes et rôles

**Connexion désactivée par défaut jusqu'à la finale** : le tableau de bord et la page Caméra s'ouvrent directement, avec
les droits de l'administrateur. Pour la réactiver (accès public par le tunnel, version finale), lancer le serveur avec
`PV_AUTH=1` (PowerShell : `$env:PV_AUTH = "1"` avant la commande uvicorn).

Quand elle est activée : pas d'inscription libre : l'administrateur crée les comptes. **Administrateur** (caméras, comptes), **agent** (traite les
alertes, nomme les objets inconnus, page Caméra), **observateur** (consultation seule, pour un jury ou un partenaire).
Mots de passe hachés (scrypt), session par cookie HttpOnly, essais de connexion limités, décisions signées et journalisées.
Au premier lancement, le compte `admin` est créé : son mot de passe vient de `PV_ADMIN_PASSWORD`, sinon il est tiré au
hasard, affiché dans la console et écrit dans `runtime/admin_password.txt`.

### Objets inconnus et niveaux d'alerte

YOLO ne voit que ses 31 classes. Chaque caméra fixe garde aussi une image de référence de la piste propre
(`app/unknown.py`) : une zone nouvelle et immobile au moins 3 s est signalée comme **objet inconnu**, même hors des
classes apprises. Lumière normalisée, référence mise à jour lentement hors des objets, recalage automatique si la caméra
bouge, recalage manuel par l'agent. Deux niveaux : **urgent** (débris connu, confiance ≥ 0,6, alarme sonore) et
**à surveiller** (confiance plus basse ou objet inconnu). L'agent peut nommer un objet inconnu ; les décisions alimentent
la file « à apprendre » pour le prochain réentraînement.

### Nommer les objets inconnus et préparer le réentraînement

- **Famille puis nom** (`app/catalogue.py`) : l'agent choisit une famille parmi 10 (pièce métallique, outil, caoutchouc
  ou pneu…), puis un nom précis facultatif. Les noms liés aux 31 classes du modèle sont en français (« Boulon » → `Bolt`).
- **Idée du modèle** : pour un objet inconnu, YOLO est relancé avec un seuil très bas sur la zone ; sa meilleure idée
  (« Rondelle 42 % ») est pré-sélectionnée, l'agent valide ou corrige.
- **Nom libre « Autre (préciser) »** : enregistré **en attente** ; l'administrateur le valide (orthographe, famille) ou le
  fusionne avec un nom existant. Pas de doublons dans les classes.
- **Rafale d'images** : jusqu'à 10 images par alerte, une par seconde tant que l'objet reste visible.
- **Compteur par nom** : la file « à apprendre » montre « Bague : 12/30 images ». Un nouveau nom devient une classe à
  part à partir de 30 images (`PV_SEUIL_CLASSE`) ; avant, ses images sont exportées dans la classe commune
  **« Corps étranger »**, qui apprend au modèle l'idée générale d'objet étranger.
- **Multiplier les images** : `python tools/augmenter_copier_coller.py export.zip dataset` découpe chaque objet et le recolle
  sur d'autres images de piste (taille, position, lumière), et sépare la validation par alerte (images réelles seulement).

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
- **Téléphone par internet** : type « Téléphone » ; sur le téléphone, ouvrir `/camera.html`, se connecter (compte agent) et toucher Démarrer. Exige https (ou localhost) : c'est le mode à utiliser avec la station en ligne.
- **Webcam du PC** : source `0`.
- **Fichier de test** : chemin d'une vidéo, lue en boucle comme un flux continu (`python tools/make_test_video.py` en fabrique une à partir du jeu de test).

Réglages par variables d'environnement : `PV_MODEL`, `PV_CONF` (seuil, 0,35), `PV_URGENT_CONF` (seuil « urgent », 0,6), `PV_FPS` (analyses par seconde et par caméra, 4), `PV_CONFIRM_S` (durée d'immobilité avant alerte, 2 s), `PV_UNKNOWN_CONFIRM_S` (3 s pour un objet inconnu), `PV_ADMIN_PASSWORD`, `PV_RUNTIME`, `PV_DEMO=1` (caméra de démonstration), `PV_AUTH=1` (connexion), `PV_IMAGES_PAR_ALERTE` (10), `PV_RAFALE_S` (1 s), `PV_SEUIL_CLASSE` (30).

### Téléphones des agents (page Agent) et position des débris

Sur le téléphone de chaque agent : ouvrir `/agent.html` (ou `/agent`), se connecter, puis « Ajouter à l'écran d'accueil ».
L'agent reçoit chaque alerte en direct (vibration, son, bannière), avec la photo, la zone et, si le capteur envoie une
position, la **distance et la direction du débris** (radar, boussole si le téléphone en a une, lien vers Maps).
« J'y vais » prévient les autres ; « Débris retiré » enregistre la position du téléphone de l'agent, à côté du débris :
c'est la position relevée sur place (à la précision du GPS près), qui alimente l'historique.

D'où vient la position d'une alerte :
- **caméra embarquée** (camionnette) : GPS du véhicule, envoyé chaque seconde par le mini-PC sur
  `POST /api/cameras/{id}/position` (`{"lat", "lon", "acc", "heading"}`) ; en démonstration, la page Caméra du téléphone
  envoie son propre GPS avec chaque image. Le débris est dans le champ de la caméra : la zone de recherche annoncée est
  `PV_PORTEE_M` (20 m, à mesurer au pilote) plus l'erreur du GPS ;
- **caméra fixe** : position saisie à l'ajout du capteur (« latitude, longitude ») ;
- sinon : zone seulement.

La localisation du téléphone, comme sa caméra, exige une adresse https : tunnel ci-dessous, ou, sans internet,
**`lancer_wifi_https.bat`** qui lance la station en https sur le Wi-Fi local (`https://<adresse du PC>:8443/agent.html`,
certificat auto-signé fabriqué par openssl de Git, à accepter une fois sur chaque téléphone). Si le téléphone n'arrive pas
à joindre la station, ouvrir le port 8443 du pare-feu Windows pour les réseaux privés (PowerShell administrateur) :
`New-NetFirewallRule -DisplayName "PisteVision https (Wi-Fi local)" -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow -Profile Private`.

Tests sans caméra : `python tools/test_serveur.py` (comptes, rôles, objet inconnu, décisions, export, positions GPS et page Agent) et
`python tools/simuler_telephone.py --camera <id> --password <...>` (faux téléphone pour répéter la démo).

## Accès en ligne pour une démonstration (tunnel Cloudflare)

La station tourne sur le PC ; un tunnel Cloudflare gratuit lui donne une adresse https publique temporaire
(`https://xxxx.trycloudflare.com`), ce qui permet aussi d'utiliser la page Caméra d'un téléphone en 4G.

1. Installer `cloudflared.exe` (par défaut dans `D:\Outils\cloudflared\`, sinon variable `PV_CLOUDFLARED`).
2. Double-cliquer sur `lancer_en_ligne.bat` : la station démarre, le tunnel s'ouvre, l'adresse s'affiche et est copiée.
3. Appuyer sur Entrée dans la fenêtre pour tout arrêter.

L'adresse change à chaque lancement et n'existe que tant que le PC est allumé. Le tunnel ne transmet pas le flux temps
réel (SSE) : le tableau de bord bascule alors seul en actualisation toutes les 3 s. **Le tunnel est optionnel** : en
exploitation, la station reste sur le réseau local de l'aéroport, sans internet.

## Mise en ligne (Hugging Face Spaces, offre payante)

1. `python tools/preparer_hf_space.py` assemble `dist/hf-space/` (application, modèle ONNX, vidéo de démo, `Dockerfile`, fiche du Space).
2. Sur huggingface.co : **New Space**, SDK **Docker**, matériel **CPU basic** (gratuit).
3. **Settings → Variables and secrets** : ajouter le secret `PV_ADMIN_PASSWORD`.
4. **Files → Add file → Upload files** : glisser le *contenu* de `dist/hf-space/`, puis **Commit**. Le Space se construit seul.
5. Ouvrir l'adresse directe `https://<compte>-<space>.hf.space` (et `/camera.html` sur un téléphone).

L'instance en ligne est remise à zéro à chaque redémarrage (base dans `/tmp`) : c'est une démonstration. Pour un
aéroport, la même application tourne en local, sans internet, et aucune image ne quitte le réseau.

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
| Comptes et rôles, objets inconnus, deux niveaux d'alerte, page Caméra pour téléphone | Réentraînement avec les images de la file « à apprendre » et les données locales |
| Surveillance de l'état des capteurs, reconnexion automatique | Tests sur une vraie piste, avec autorisation |
| Fonctionnement 100 % local, sans internet | Notifications vers un canal validé par l'exploitant |

**Ce prototype de recherche n'est pas un système certifié.** Aucune intervention ne doit être déclenchée sans vérification humaine et sans respect des procédures de l'aéroport.
