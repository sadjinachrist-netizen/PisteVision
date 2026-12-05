"""Test de bout en bout du serveur, sans caméra réelle.

Vérifie : connexion et rôles, caméra « téléphone » qui reçoit des images,
détection d'un objet inconnu (bague dessinée sur un fond de goudron), niveaux
d'alerte, décision signée par l'agent et file « à apprendre ».

Usage : python tools/test_serveur.py   (nécessite httpx ; base temporaire, rien n'est écrit dans runtime/)
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

tmp = tempfile.mkdtemp(prefix="pv_test_")
os.environ["PV_RUNTIME"] = tmp
os.environ["PV_ADMIN_PASSWORD"] = "admin-test-123"
os.environ["PV_AUTH"] = "1"  # ce test vérifie aussi les comptes : connexion activée
# YOLO rendu « aveugle » : la bague joue le rôle d'un objet absent des 31 classes (seule la brique 1 peut la voir).
os.environ["PV_CONF"] = "0.99"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

rng = np.random.default_rng(0)
ASPHALT = cv2.GaussianBlur((rng.normal(105, 18, (480, 640)).clip(0, 255)).astype(np.uint8), (3, 3), 0)
ASPHALT = cv2.cvtColor(ASPHALT, cv2.COLOR_GRAY2BGR)


def frame(with_ring: bool) -> bytes:
    img = ASPHALT.copy()
    # Petit bruit d'un capteur réel : la comparaison ne doit pas réagir à ça.
    img = cv2.add(img, rng.integers(0, 6, img.shape, dtype=np.uint8))
    if with_ring:
        cv2.circle(img, (420, 300), 18, (40, 190, 230), 6)  # bague dorée
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


def check(cond: bool, msg: str) -> None:
    print(("OK   " if cond else "ÉCHEC") + " " + msg)
    if not cond:
        raise SystemExit(1)


with TestClient(app) as c:
    check(c.get("/api/alerts").status_code == 401, "API refusée sans connexion")
    check(c.post("/api/login", json={"username": "admin", "password": "faux"}).status_code == 401, "mauvais mot de passe refusé")
    r = c.post("/api/login", json={"username": "admin", "password": "admin-test-123"})
    check(r.status_code == 200 and r.json()["role"] == "admin", "connexion administrateur")

    # Comptes
    check(c.post("/api/users", json={"username": "agent1", "full_name": "Agent Un", "role": "agent",
                                      "password": "court"}).status_code == 400, "mot de passe trop court refusé")
    for u, role in (("agent1", "agent"), ("jury", "observateur")):
        r = c.post("/api/users", json={"username": u, "full_name": u.capitalize(), "role": role, "password": "motdepasse1"})
        check(r.status_code == 200, f"compte {u} ({role}) créé")

    cam = c.post("/api/cameras", json={"name": "Téléphone test", "zone": "Piste 04", "source": "navigateur"}).json()
    check(cam["source"].startswith("navigateur-"), "caméra téléphone créée")
    cid = cam["id"]

    # Observateur : lecture seule
    obs = TestClient(app)
    obs.post("/api/login", json={"username": "jury", "password": "motdepasse1"})
    check(obs.get("/api/alerts").status_code == 200, "observateur : lecture autorisée")
    check(obs.post(f"/api/cameras/{cid}/frame", content=frame(False)).status_code == 403, "observateur : envoi d'images refusé")
    check(obs.post("/api/cameras", json={"name": "x", "zone": "y", "source": "0"}).status_code == 403,
          "observateur : ajout de caméra refusé")

    # Agent : envoie les images, d'abord la piste propre, puis la bague
    ag = TestClient(app)
    ag.post("/api/login", json={"username": "agent1", "password": "motdepasse1"})
    check(ag.post("/api/cameras", json={"name": "x", "zone": "y", "source": "0"}).status_code == 403,
          "agent : ajout de caméra refusé (réservé à l'administrateur)")
    for _ in range(14):  # ~3,5 s de piste propre : calibrage de la référence
        r = ag.post(f"/api/cameras/{cid}/frame", content=frame(False))
        time.sleep(0.25)
    check(r.status_code == 200 and r.json()["comparaison"]["etat"] == "actif", "référence « piste propre » calibrée")
    n_before = len(ag.get("/api/alerts").json())
    check(n_before == 0, "aucune fausse alerte sur la piste propre")
    for _ in range(24):  # ~6 s avec la bague
        ag.post(f"/api/cameras/{cid}/frame", content=frame(True))
        time.sleep(0.25)
    alerts = ag.get("/api/alerts").json()
    print("   alertes :", [(x["kind"], x["label"], x["conf"], x["level"]) for x in alerts])
    unknown = [a for a in alerts if a["kind"] == "inconnu"]
    check(len(unknown) == 1, f"objet inconnu signalé une seule fois ({len(alerts)} alerte(s) au total)")
    a = unknown[0]
    check(a["level"] == "surveiller", "objet inconnu classé « à surveiller »")
    check(400 <= (a["x1"] + a["x2"]) / 2 <= 440 and 280 <= (a["y1"] + a["y2"]) / 2 <= 320, "cadre placé sur la bague")

    # Décision de l'agent, signée automatiquement, avec un nom
    r = ag.patch(f"/api/alerts/{a['id']}", json={"status": "confirme", "label_agent": "Bague"})
    check(r.status_code == 200 and r.json()["decided_by"] == "Agent1" and r.json()["label_agent"] == "Bague",
          "décision signée par l'agent connecté, objet nommé « Bague »")
    check(obs.patch(f"/api/alerts/{a['id']}", json={"status": "traite"}).status_code == 403, "observateur : décision refusée")

    learn = ag.get("/api/apprentissage").json()
    check(learn["positives"] == 1 and "Bague" in learn["noms"], "file « à apprendre » : 1 image, nom « Bague »")
    z = ag.get("/api/apprentissage.zip")
    check(z.status_code == 200 and z.content[:2] == b"PK", "export ZIP au format YOLO")

    s = ag.get("/api/stats").json()
    check(s["heures_camera"] > 0, f"temps de surveillance compté ({s['heures_camera']} h)")
    check(c.post("/api/logout").status_code == 200 and c.get("/api/alerts").status_code == 401, "déconnexion")

print("\nTous les tests sont passés.")
