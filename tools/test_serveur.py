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
    for _ in range(24):  # ~6 s avec la bague ; le téléphone envoie aussi sa position GPS (rôle de la camionnette)
        ag.post(f"/api/cameras/{cid}/frame", content=frame(True), headers={"X-PV-GPS": "6.1656,1.2544,6,45"})
        time.sleep(0.25)
    alerts = ag.get("/api/alerts").json()
    print("   alertes :", [(x["kind"], x["label"], x["conf"], x["level"]) for x in alerts])
    unknown = [a for a in alerts if a["kind"] == "inconnu"]
    check(len(unknown) == 1, f"objet inconnu signalé une seule fois ({len(alerts)} alerte(s) au total)")
    a = unknown[0]
    check(a["level"] == "surveiller", "objet inconnu classé « à surveiller »")
    check(400 <= (a["x1"] + a["x2"]) / 2 <= 440 and 280 <= (a["y1"] + a["y2"]) / 2 <= 320, "cadre placé sur la bague")

    check("suggestion" in a, f"suggestion du modèle enregistrée ({a['suggestion']} {a['suggestion_conf']})")
    check(a["lat"] == 6.1656 and a["lon"] == 1.2544 and a["pos_source"] == "vehicule" and a["pos_prec"] == 26,
          "alerte localisée : GPS du véhicule, zone de recherche = portée caméra 20 m + GPS ±6 m")

    # Catalogue : familles + noms, dont les classes du modèle en français
    cat = ag.get("/api/noms").json()
    boulon = next((n for n in cat["noms"] if n["nom"] == "Boulon"), None)
    check(len(cat["familles"]) == 10 and boulon and boulon["classe"] == "Bolt", "catalogue : 10 familles, « Boulon » lié à Bolt")

    # Décision de l'agent : famille + nom du catalogue (orthographe corrigée par le catalogue)
    r = ag.patch(f"/api/alerts/{a['id']}", json={"status": "confirme", "label_agent": "bague", "famille": "metal"})
    check(r.status_code == 200 and r.json()["decided_by"] == "Agent1" and r.json()["label_agent"] == "Bague"
          and r.json()["famille_agent"] == "metal", "décision signée par l'agent, objet nommé « Bague » (Pièce métallique)")
    check(obs.patch(f"/api/alerts/{a['id']}", json={"status": "traite"}).status_code == 403, "observateur : décision refusée")
    check(ag.patch(f"/api/alerts/{a['id']}", json={"status": "confirme", "famille": "xyz"}).status_code == 400,
          "famille inconnue refusée")

    # Rafale : l'objet reste visible, d'autres images sont gardées pour l'apprentissage
    for _ in range(12):
        ag.post(f"/api/cameras/{cid}/frame", content=frame(True))
        time.sleep(0.25)
    learn = ag.get("/api/apprentissage").json()
    bague = next((e for e in learn["par_nom"] if e["nom"] == "Bague"), None)
    check(bague and bague["images"] >= 3 and bague["alertes"] == 1,
          f"rafale : {bague and bague['images']} images pour 1 alerte")
    check(bague["export"] == "Corps étranger" and bague["objectif"] == learn["seuil"],
          f"« Bague » ({bague['images']}/{learn['seuil']} images) exportée en « Corps étranger » en attendant")

    # Nom tapé librement : en attente, l'agent ne peut pas le valider, l'administrateur le fusionne
    r = ag.patch(f"/api/alerts/{a['id']}", json={"status": "confirme", "label_agent": "Anneau doré", "famille": "metal"})
    pending = [n for n in ag.get("/api/noms").json()["noms"] if n["statut"] == "en_attente"]
    check(r.json()["label_agent"] == "Anneau doré" and [n["nom"] for n in pending] == ["Anneau doré"],
          "nom libre « Anneau doré » enregistré en attente")
    check(ag.post(f"/api/noms/{pending[0]['id']}/fusionner", json={"vers": boulon["id"]}).status_code == 403,
          "agent : validation des noms refusée")
    bague_id = next(n["id"] for n in cat["noms"] if n["nom"] == "Bague")
    r = c.post(f"/api/noms/{pending[0]['id']}/fusionner", json={"vers": bague_id})
    check(r.status_code == 200 and c.get(f"/api/alerts").json()[0]["label_agent"] == "Bague"
          and not [n for n in c.get("/api/noms").json()["noms"] if n["statut"] == "en_attente"],
          "administrateur : « Anneau doré » fusionné dans « Bague »")
    check(c.post("/api/noms", json={"famille": "metal", "nom": "Bague"}).status_code == 409, "doublon de nom refusé")
    check(c.post("/api/noms", json={"famille": "outil", "nom": "Coupe-ongles"}).status_code == 200, "nom ajouté au catalogue")

    # Export : « Corps étranger » tant qu'il manque des images, classe à part au-delà du seuil
    import zipfile  # noqa: E402
    # La rafale continue en arrière-plan : une image peut arriver entre deux requêtes, d'où l'encadrement avant / après.
    n_bague = lambda: next(e["images"] for e in ag.get("/api/apprentissage").json()["par_nom"] if e["nom"] == "Bague")  # noqa: E731
    avant = n_bague()
    z = ag.get("/api/apprentissage.zip")
    apres = n_bague()
    zf = zipfile.ZipFile(__import__("io").BytesIO(z.content))
    classes = zf.read("classes.txt").decode("utf-8").split()
    labels = [n for n in zf.namelist() if n.startswith("labels/")]
    check(z.status_code == 200 and classes[-2:] == ["Corps", "étranger"] and avant <= len(labels) <= apres
          and "noms.csv" in zf.namelist(), f"export YOLO : {len(labels)} images, dernière classe « Corps étranger »")
    zf1 = zipfile.ZipFile(__import__("io").BytesIO(ag.get("/api/apprentissage.zip?seuil=1").content))
    check("Bague" in zf1.read("classes.txt").decode("utf-8").splitlines(), "export avec seuil 1 : « Bague » devient une classe")
    tmpzip = Path(tmp) / "export.zip"
    tmpzip.write_bytes(z.content)

    s = ag.get("/api/stats").json()
    check(s["heures_camera"] > 0, f"temps de surveillance compté ({s['heures_camera']} h)")
    # Statistiques annuelles : l'année dernière, 3 boulons et 1 écrou ; 3 faux positifs « écrou » ne comptent pas
    from datetime import datetime as _dt  # noqa: E402
    from app.main import S, year_report  # noqa: E402
    an = _dt.now().year - 1
    for i, (lab, st) in enumerate([("Bolt", "traite"), ("Bolt", "traite"), ("Bolt", "a_verifier"), ("Nut", "traite"),
                                   ("Nut", "faux_positif"), ("Nut", "faux_positif"), ("Nut", "faux_positif")]):
        ts = f"{an}-0{i + 1}-15T10:00:00"
        S.db.add_alert({"id": f"ST-{i}", "camera_id": cid, "camera_name": "Test", "zone": "Piste 04", "label": lab,
                        "conf": 0.8, "created_at": ts, "last_seen_at": ts, "status": st, "kind": "connu", "level": "urgent"})
    st = ag.get(f"/api/stats/annee?annee={an}").json()
    check(st["total"] == 4 and st["top"]["nom"] == "Boulon" and st["top"]["n"] == 3 and st["par_statut"]["faux_positif"] == 3,
          f"bilan {an} : Boulon premier (3 sur 4), faux positifs exclus")
    st = ag.get(f"/api/stats/annee?annee={an}&base=confirmes").json()
    check(st["total"] == 3 and st["top"]["n"] == 2, "bilan sur les seuls débris confirmés")
    csvr = ag.get(f"/api/stats/annee.csv?annee={an}")
    check(csvr.status_code == 200 and "1;Boulon;" in csvr.text, "bilan exporté en CSV")
    check(ag.get("/api/stats/annee?base=autre").status_code == 400, "base de calcul inconnue refusée")
    year_report(); year_report()
    bilans = [e for e in ag.get("/api/events?limit=50").json() if e["message"].startswith(f"Bilan de l'année {an}")]
    check(len(bilans) == 1 and "Boulon" in bilans[0]["message"], "bilan de l'année inscrit une seule fois au journal")
    # Partie mobile : position GPS des capteurs et des alertes, « J'y vais », position relevée sur place
    from app.main import parse_gps  # noqa: E402
    check(parse_gps("abc") is None and parse_gps("0,0") is None and parse_gps("95,1") is None
          and parse_gps("6.1,1.2,5,370") == {"lat": 6.1, "lon": 1.2, "acc": 5.0, "heading": 10.0}
          and parse_gps("6.1,1.2") == {"lat": 6.1, "lon": 1.2, "acc": None, "heading": None}, "lecture de l'en-tête GPS")
    r = c.post("/api/cameras", json={"name": "Fixe C-02", "zone": "Seuil 22", "source": "rtsp://10.0.0.9/x", "lat": 6.17, "lon": 1.26})
    check(r.status_code == 200 and r.json()["lat"] == 6.17, "caméra fixe enregistrée avec sa position GPS")
    fixe = r.json()["id"]
    check(c.post("/api/cameras", json={"name": "y", "zone": "z", "source": "rtsp://10.0.0.8/x", "lat": 6.17}).status_code == 400
          and c.post("/api/cameras", json={"name": "y", "zone": "z", "source": "rtsp://10.0.0.8/x", "lat": 120, "lon": 1}).status_code == 400,
          "position de caméra incomplète ou impossible refusée")
    check(S.workers[fixe].position(20) == {"lat": 6.17, "lon": 1.26, "pos_source": "camera", "pos_prec": None},
          "caméra fixe sans GPS de véhicule : position de la caméra")
    check(ag.post(f"/api/cameras/{fixe}/position", json={"lat": 6.18, "lon": 1.27, "acc": 4}).status_code == 200
          and S.workers[fixe].position(20)["pos_source"] == "vehicule", "GPS du mini-PC embarqué reçu par la station")
    check(obs.post(f"/api/cameras/{fixe}/position", json={"lat": 6.18, "lon": 1.27}).status_code == 403
          and ag.post(f"/api/cameras/{fixe}/position", json={"lat": 0, "lon": 0}).status_code == 400, "position : observateur et 0,0 refusés")
    S.workers[fixe].gps["ts"] -= 60
    check(S.workers[fixe].position(20)["pos_source"] == "camera", "GPS trop ancien ignoré")
    S.workers[cid].gps = None
    check(S.workers[cid].position(20) == {}, "ni GPS ni position fixe : zone seulement")
    ts = _dt.now().isoformat(timespec="seconds")
    S.db.add_alert({"id": "GP-1", "camera_id": cid, "camera_name": "Test", "zone": "Piste 04", "label": "Bolt", "conf": 0.9,
                    "created_at": ts, "last_seen_at": ts, "kind": "connu", "level": "urgent", "lat": 6.1656, "lon": 1.2544,
                    "pos_source": "vehicule", "pos_prec": 26})
    r = ag.post("/api/alerts/GP-1/prendre")
    check(r.status_code == 200 and r.json()["prise_par"] == "Agent1" and r.json()["status"] == "a_verifier", "« J'y vais » enregistré")
    check(obs.post("/api/alerts/GP-1/prendre").status_code == 403, "observateur : « J'y vais » refusé")
    r = ag.patch("/api/alerts/GP-1", json={"status": "traite", "lat": 6.16571, "lon": 1.25452, "acc": 7.4})
    check(r.status_code == 200 and r.json()["found_lat"] == 6.16571 and r.json()["found_prec"] == 7.4,
          "débris retiré : position relevée sur place par le téléphone de l'agent")
    check(ag.post("/api/alerts/GP-1/prendre").status_code == 409, "alerte close : « J'y vais » refusé")
    ev = [e["message"] for e in ag.get("/api/events?limit=20").json() if e["alert_id"] == "GP-1"]
    check(any("part vers le débris" in m for m in ev) and any("position relevée sur place" in m for m in ev), "journal : départ et position sur place")
    check("found_lat" in ag.get("/api/alerts.csv").text, "positions dans l'export CSV")
    r = ag.get("/agent", follow_redirects=False)
    check(r.status_code in (302, 307) and r.headers["location"] == "/agent.html" and ag.get("/agent.html").status_code == 200
          and ag.get("/manifest.json").json()["start_url"] == "/agent.html", "page Agent et manifeste servis")
    check(c.post("/api/logout").status_code == 200 and c.get("/api/alerts").status_code == 401, "déconnexion")

print("\nTous les tests sont passés.")
