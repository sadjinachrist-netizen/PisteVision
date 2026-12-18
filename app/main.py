"""PisteVision — serveur de la station au sol.

Lance :  uvicorn app.main:app --host 0.0.0.0 --port 8000 --timeout-graceful-shutdown 2
Puis ouvre http://localhost:8000 (le mot de passe administrateur s'affiche dans la console au premier lancement).
"""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import os
import shutil
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import auth
from .catalogue import FAMILLE_IDS, FAMILLES, FOREIGN_CLASS, NOMS
from .camera import PUSH_PREFIX, CameraWorker
from .db import ROLES, STATUSES, Database, now_iso
from .detector import YoloOnnxDetector, draw
from .tracker import Track, iou
from .unknown import UNKNOWN_LABEL
from .video_analysis import VideoAnalyzer

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = Path(os.getenv("PV_RUNTIME", ROOT / "runtime"))
SNAPSHOTS = RUNTIME / "snapshots"
BURST_MAX = int(os.getenv("PV_IMAGES_PAR_ALERTE", 10))     # images gardées par alerte pour l'apprentissage
BURST_EVERY_S = float(os.getenv("PV_RAFALE_S", 1.0))       # une image par seconde tant que l'objet est là
SEUIL_CLASSE = int(os.getenv("PV_SEUIL_CLASSE", 30))       # images nécessaires pour qu'un nouveau nom devienne une classe
RAW = RUNTIME / "raw"
MODEL_PATH = Path(os.getenv("PV_MODEL", ROOT / "models" / "pistevision_yolov8n.onnx"))
DEMO_VIDEO = Path(os.getenv("PV_DEMO_VIDEO", ROOT / "runtime" / "test_piste.mp4"))
SETTINGS = {
    "conf": float(os.getenv("PV_CONF", 0.35)),
    "urgent_conf": float(os.getenv("PV_URGENT_CONF", 0.6)),
    "proc_fps": float(os.getenv("PV_FPS", 4)),
    "confirm_s": float(os.getenv("PV_CONFIRM_S", 2.0)),
    "unknown_confirm_s": float(os.getenv("PV_UNKNOWN_CONFIRM_S", 3.0)),
    "forget_s": float(os.getenv("PV_FORGET_S", 3.0)),
}
MAX_FRAME_BYTES = 2_000_000
# Caméra embarquée : un petit débris n'est détecté qu'à quelques dizaines de mètres au plus.
# La position de l'alerte est celle du véhicule ; le débris est dans ce rayon (à mesurer au pilote).
PORTEE_M = float(os.getenv("PV_PORTEE_M", 20))
MAX_VIDEO_BYTES = int(os.getenv("PV_VIDEO_MAX_MO", 1024)) * 1024 * 1024
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp"}


class Broadcaster:
    """Diffuse les événements aux tableaux de bord ouverts (Server-Sent Events)."""

    def __init__(self) -> None:
        self.queues: set[asyncio.Queue] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    def publish(self, kind: str, data: dict) -> None:
        if not self.loop:
            return
        msg = f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        for q in list(self.queues):
            self.loop.call_soon_threadsafe(q.put_nowait, msg)


class State:
    db: Database
    detector: YoloOnnxDetector | None = None
    videos: VideoAnalyzer | None = None
    workers: dict[int, CameraWorker] = {}
    bus = Broadcaster()
    started = time.time()
    started_iso = now_iso()
    limiter = auth.LoginLimiter()


S = State()


def log(type_: str, message: str, camera_id: int | None = None, alert_id: str | None = None) -> None:
    S.bus.publish("event", S.db.log(type_, message, camera_id, alert_id))


def valid_pos(lat, lon) -> bool:
    try:
        return -90 <= float(lat) <= 90 and -180 <= float(lon) <= 180 and not (float(lat) == 0 and float(lon) == 0)
    except (TypeError, ValueError):
        return False


def parse_gps(header: str | None) -> dict | None:
    """En-tête X-PV-GPS envoyé par la page Caméra : « lat,lon[,précision m[,cap °]] »."""
    if not header:
        return None
    try:
        v = [float(x) if x.strip() not in ("", "null", "NaN") else None for x in header.split(",")[:4]]
    except ValueError:
        return None
    v += [None] * (4 - len(v))
    if not valid_pos(v[0], v[1]):
        return None
    return {"lat": v[0], "lon": v[1], "acc": v[2] if v[2] is not None and 0 <= v[2] < 10_000 else None,
            "heading": v[3] % 360 if v[3] is not None else None}


def alert_level(kind: str, conf: float) -> str:
    """Deux niveaux : « urgent » (débris connu, confiance haute) et « à surveiller » (doute ou objet inconnu)."""
    return "urgent" if kind == "connu" and conf >= SETTINGS["urgent_conf"] else "surveiller"


def on_confirmed(w: CameraWorker, t: Track, frame: np.ndarray, kind: str) -> None:
    # Même objet déjà signalé et pas encore traité : on ne recrée pas d'alerte.
    # Même endroit (recouvrement) ou objet voisin signalé il y a moins de 2 minutes.
    H, W = frame.shape[:2]
    diag = (W ** 2 + H ** 2) ** 0.5
    for a in S.db.open_alerts_for_camera(w.id):
        dist = (((t.box[0] + t.box[2]) - (a["x1"] + a["x2"])) ** 2 + ((t.box[1] + t.box[3]) - (a["y1"] + a["y2"])) ** 2) ** 0.5 / 2
        recent = (datetime.now() - datetime.fromisoformat(a["last_seen_at"])).total_seconds() < 120
        if iou(t.box, (a["x1"], a["y1"], a["x2"], a["y2"])) > 0.3 or (recent and dist < 0.1 * diag):
            t.alert_id = a["id"]
            S.db.touch_alert(a["id"])
            return
    aid = S.db.next_alert_id()
    t.alert_id = aid
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    # Image brute (sans cadre) gardée pour la file « à apprendre » ; image annotée pour l'agent.
    cv2.imwrite(str(RAW / f"{aid}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    snap = frame.copy()
    x1, y1, x2, y2 = map(int, t.box)
    cv2.rectangle(snap, (x1, y1), (x2, y2), (30, 120, 210) if kind == "inconnu" else (40, 40, 220), 3)
    cv2.imwrite(str(SNAPSHOTS / f"{aid}.jpg"), snap, [cv2.IMWRITE_JPEG_QUALITY, 85])
    ts = now_iso()
    conf = round(t.best_conf, 3)
    level = alert_level(kind, conf)
    # Objet inconnu : la meilleure idée du modèle, même sous le seuil d'alerte, est proposée à l'agent.
    guess = S.detector.best_guess(frame, t.box) if kind == "inconnu" and S.detector else None
    alert = S.db.add_alert({
        "id": aid, "camera_id": w.id, "camera_name": w.cam["name"], "zone": w.cam["zone"],
        "label": t.label if kind == "connu" else UNKNOWN_LABEL, "conf": conf,
        "x1": round(t.box[0], 1), "y1": round(t.box[1], 1), "x2": round(t.box[2], 1), "y2": round(t.box[3], 1),
        "frame_w": W, "frame_h": H, "snapshot": f"{aid}.jpg", "raw": f"{aid}.jpg",
        "created_at": ts, "last_seen_at": ts, "kind": kind, "level": level,
        "suggestion": guess[0] if guess else None, "suggestion_conf": guess[1] if guess else None,
        **w.position(PORTEE_M),
    })
    S.db.add_alert_image(aid, f"{aid}.jpg", t.box, W, H)
    _last_shot[aid] = time.time()
    S.bus.publish("alert", alert)
    what = f"{t.label} ({t.best_conf:.0%})" if kind == "connu" else "objet inconnu (absent des 31 classes)"
    niveau = "URGENT" if level == "urgent" else "à surveiller"
    log("alerte", f"{aid} [{niveau}] : {what} immobile depuis {t.last_seen - t.first_seen:.1f} s — vérification requise",
        w.id, aid)


def on_status(w: CameraWorker, status: str) -> None:
    S.bus.publish("camera", w.info())
    if status == "hors_ligne":
        log("panne", f"{w.cam['name']} ne répond plus — zone {w.cam['zone']} non surveillée", w.id)
    elif status == "en_ligne":
        log("systeme", f"{w.cam['name']} en ligne", w.id)


_last_touch: dict[str, float] = {}
_last_shot: dict[str, float] = {}


def on_still_seen(w: CameraWorker, t: Track, frame: np.ndarray) -> None:
    """Objet d'une alerte toujours visible : on met l'alerte à jour et on garde une rafale d'images pour l'apprentissage."""
    aid, now = t.alert_id, time.time()
    if now - _last_touch.get(aid, 0) >= 5:
        _last_touch[aid] = now
        S.db.touch_alert(aid)
    if now - _last_shot.get(aid, 0) < BURST_EVERY_S:
        return
    _last_shot[aid] = now
    a = S.db.alert(aid)
    if not a or a["status"] not in ("a_verifier", "confirme"):
        return
    n = S.db.count_alert_images(aid)
    if n >= BURST_MAX:
        return
    name = f"{aid}_{n + 1:02d}.jpg"
    RAW.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(RAW / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    S.db.add_alert_image(aid, name, t.box, frame.shape[1], frame.shape[0])


def start_worker(cam: dict) -> None:
    w = CameraWorker(cam, S.detector, SETTINGS, on_confirmed, on_status, on_still_seen)
    S.workers[cam["id"]] = w
    w.start()


@asynccontextmanager
async def lifespan(app: FastAPI):
    S.bus.loop = asyncio.get_running_loop()
    S.db = Database(RUNTIME / "pistevision.db")
    S.db.seed_noms(FAMILLE_IDS, NOMS)
    msg = auth.bootstrap_admin(S.db, RUNTIME / "admin_password.txt")
    if msg:
        log("systeme", msg)
    if MODEL_PATH.exists():
        S.detector = YoloOnnxDetector(str(MODEL_PATH), conf=SETTINGS["conf"])
        shutil.rmtree(RUNTIME / "videos", ignore_errors=True)  # analyses vidéo d'une session précédente
        S.videos = VideoAnalyzer(S.detector, RUNTIME / "videos")
        log("systeme", f"Modèle chargé : {MODEL_PATH.name} ({len(S.detector.names)} classes)")
    else:
        log("panne", f"Modèle introuvable : {MODEL_PATH} — aucune détection possible")
    # Instance de démonstration : une caméra de test tourne dès le démarrage (vidéo en boucle).
    if os.getenv("PV_DEMO") == "1" and not S.db.cameras() and DEMO_VIDEO.exists():
        S.db.add_camera("Caméra démo", "Piste 04 · secteur A", str(DEMO_VIDEO), "visible", 1, unknown=False)
        log("systeme", "Caméra de démonstration ajoutée (vidéo de test en boucle)")
    for cam in S.db.cameras():
        if cam["enabled"]:
            start_worker(cam)
    report_task = asyncio.create_task(year_report_loop())
    yield
    report_task.cancel()
    for w in S.workers.values():
        w.stop()


app = FastAPI(title="PisteVision", version="0.2.0", lifespan=lifespan)


# ---------- Authentification ----------
# Connexion désactivée par défaut jusqu'à la finale : chaque requête agit comme l'administrateur.
# Pour la réactiver (accès public par tunnel, version finale) : PV_AUTH=1.
AUTH = os.getenv("PV_AUTH", "0") == "1"
PUBLIC_API = {"/api/login", "/api/health"}


def open_user() -> dict:
    """Utilisateur appliqué à toutes les requêtes quand la connexion est désactivée : le premier administrateur."""
    for u in S.db.users():
        if u["role"] == "admin" and u["active"]:
            return u
    return {"id": None, "username": "station", "full_name": "Station au sol", "role": "admin", "active": 1}


def is_https(request: Request) -> bool:
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").startswith("https")


@app.middleware("http")
async def require_login(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and not AUTH:
        request.state.user = open_user()
    elif path.startswith("/api/") and path not in PUBLIC_API:
        token = request.cookies.get(auth.COOKIE)
        user = S.db.session_user(token) if token else None
        if not user:
            return JSONResponse({"detail": "Connexion requise"}, status_code=401)
        request.state.user = user
    response = await call_next(request)
    if path == "/" or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-cache"  # toujours la dernière version de l'interface après une mise à jour
    return response


def user_of(request: Request) -> dict:
    return request.state.user


def need(right: str):
    def dep(request: Request) -> dict:
        u = request.state.user
        if u["role"] not in auth.CAN[right]:
            raise HTTPException(403, "Votre rôle ne permet pas cette action")
        return u
    return dep


class LoginIn(BaseModel):
    username: str
    password: str


@app.post("/api/login")
def login(body: LoginIn, request: Request):
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()
    if S.limiter.blocked(ip):
        raise HTTPException(429, "Trop d'essais. Réessayez dans quelques minutes.")
    u = S.db.user_by_name(body.username.strip().lower())
    if not u or not u["active"] or not auth.check_password(body.password, u["pw_hash"]):
        S.limiter.fail(ip)
        raise HTTPException(401, "Identifiant ou mot de passe incorrect")
    S.limiter.reset(ip)
    token = auth.new_token()
    S.db.add_session(token, u["id"], auth.SESSION_HOURS)
    log("connexion", f"{u['full_name']} ({u['role']}) s'est connecté")
    resp = JSONResponse(auth.public_user(u))
    https = is_https(request)
    # SameSite=None (avec Secure) permet aussi l'affichage dans la page d'un hébergeur (iframe).
    resp.set_cookie(auth.COOKIE, token, max_age=auth.SESSION_HOURS * 3600, httponly=True, secure=https,
                    samesite="none" if https else "lax", path="/")
    return resp


@app.post("/api/logout")
def logout(request: Request):
    S.db.delete_session(request.cookies.get(auth.COOKIE, ""))
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(auth.COOKIE, path="/")
    return resp


@app.get("/api/me")
def me(u: dict = Depends(user_of)):
    return {**auth.public_user(u), "auth": AUTH}


class PasswordIn(BaseModel):
    old_password: str
    new_password: str


@app.post("/api/me/password")
def change_password(body: PasswordIn, u: dict = Depends(user_of)):
    full = S.db.user(u["id"])
    if not auth.check_password(body.old_password, full["pw_hash"]):
        raise HTTPException(400, "Mot de passe actuel incorrect")
    err = auth.validate_password(body.new_password)
    if err:
        raise HTTPException(400, err)
    S.db.set_password(u["id"], auth.hash_password(body.new_password))
    log("systeme", f"{u['full_name']} a changé son mot de passe")
    return {"ok": True}


# ---------- Comptes (administrateur) ----------
class UserIn(BaseModel):
    username: str
    full_name: str
    role: str
    password: str


@app.get("/api/users")
def list_users(_: dict = Depends(need("comptes"))):
    return S.db.users()


@app.post("/api/users")
def add_user(body: UserIn, admin: dict = Depends(need("comptes"))):
    username = body.username.strip().lower()
    if not username or not username.replace(".", "").replace("-", "").replace("_", "").isalnum():
        raise HTTPException(400, "Identifiant invalide (lettres, chiffres, point, tiret)")
    if body.role not in ROLES:
        raise HTTPException(400, "Rôle invalide")
    err = auth.validate_password(body.password)
    if err:
        raise HTTPException(400, err)
    if S.db.user_by_name(username):
        raise HTTPException(409, "Cet identifiant existe déjà")
    u = S.db.add_user(username, body.full_name.strip() or username, body.role, auth.hash_password(body.password))
    log("systeme", f"Compte « {username} » ({body.role}) créé par {admin['full_name']}")
    return u


class ResetIn(BaseModel):
    password: str


@app.post("/api/users/{uid}/password")
def reset_password(uid: int, body: ResetIn, admin: dict = Depends(need("comptes"))):
    target = S.db.user(uid)
    if not target:
        raise HTTPException(404, "Compte inconnu")
    err = auth.validate_password(body.password)
    if err:
        raise HTTPException(400, err)
    S.db.set_password(uid, auth.hash_password(body.password))
    log("systeme", f"Mot de passe de « {target['username']} » réinitialisé par {admin['full_name']}")
    return {"ok": True}


@app.delete("/api/users/{uid}")
def delete_user(uid: int, admin: dict = Depends(need("comptes"))):
    if uid == admin["id"]:
        raise HTTPException(400, "Vous ne pouvez pas supprimer votre propre compte")
    target = S.db.user(uid)
    if not target:
        raise HTTPException(404, "Compte inconnu")
    S.db.delete_user(uid)
    log("systeme", f"Compte « {target['username']} » supprimé par {admin['full_name']}")
    return {"ok": True}


# ---------- Santé du système ----------
@app.get("/api/health")
def health():
    cams = [w.info() for w in S.workers.values()]
    return {
        "ok": S.detector is not None,
        "uptime_s": int(time.time() - S.started),
        "modele": S.detector.info() if S.detector else None,
        "reglages": SETTINGS,
        "cameras_en_ligne": sum(c["status"] == "en_ligne" for c in cams),
        "cameras_total": len(cams),
    }


# ---------- Caméras ----------
class CameraIn(BaseModel):
    name: str
    zone: str
    source: str
    sensor: str = "visible"
    tiles: int = 1
    unknown: bool = True
    lat: float | None = None  # caméra fixe : position relevée à l'installation (facultatif)
    lon: float | None = None


class PositionIn(BaseModel):
    lat: float
    lon: float
    acc: float | None = None
    heading: float | None = None


@app.get("/api/cameras")
def list_cameras():
    return [S.workers[c["id"]].info() if c["id"] in S.workers else {**c, "status": "arretee"} for c in S.db.cameras()]


@app.post("/api/cameras")
def add_camera(c: CameraIn, u: dict = Depends(need("camera_gerer"))):
    source = c.source.strip()
    if source == PUSH_PREFIX:
        source = f"{PUSH_PREFIX}-{uuid4().hex[:8]}"  # chaque téléphone a sa propre source
    elif not source.isdigit() and "://" not in source and not Path(source).is_absolute() and (ROOT / source).exists():
        source = str(ROOT / source)  # fichier de test : chemin relatif au projet, quel que soit le dossier de lancement
    # Deux capteurs sur la même source se disputent la caméra (images noires ou brouillées).
    used = next((x for x in S.db.cameras() if x["source"] == source), None)
    if used:
        raise HTTPException(409, f"Cette source est déjà utilisée par « {used['name']} ». Retirez ce capteur d'abord.")
    if (c.lat is None) != (c.lon is None) or (c.lat is not None and not valid_pos(c.lat, c.lon)):
        raise HTTPException(400, "Position de la caméra invalide : latitude et longitude en degrés décimaux, ex. 6.1656, 1.2544")
    cam = S.db.add_camera(c.name.strip(), c.zone.strip(), source, c.sensor, max(1, min(c.tiles, 4)), c.unknown,
                          c.lat, c.lon)
    start_worker(cam)
    log("systeme", f"Caméra ajoutée par {u['full_name']} : {cam['name']} ({cam['zone']})", cam["id"])
    return cam


@app.delete("/api/cameras/{cid}")
def delete_camera(cid: int, u: dict = Depends(need("camera_gerer"))):
    w = S.workers.pop(cid, None)
    if w:
        w.stop()
    S.db.delete_camera(cid)
    log("systeme", f"Caméra {cid} retirée par {u['full_name']}", cid)
    return {"ok": True}


@app.post("/api/cameras/{cid}/recaler")
def recalibrate(cid: int, u: dict = Depends(need("camera_recaler"))):
    w = S.workers.get(cid)
    if not w:
        raise HTTPException(404, "Caméra inconnue")
    w.recalibrate()
    log("systeme", f"{w.cam['name']} : référence « piste propre » recalée par {u['full_name']}", cid)
    return {"ok": True}


@app.post("/api/cameras/{cid}/frame")
async def push_frame(cid: int, request: Request, _: dict = Depends(need("camera_envoyer"))):
    """Image envoyée par un téléphone (page Caméra), au format JPEG."""
    w = S.workers.get(cid)
    if not w or not w.is_push:
        raise HTTPException(404, "Caméra téléphone inconnue")
    data = await request.body()
    if not data or len(data) > MAX_FRAME_BYTES:
        raise HTTPException(413, "Image vide ou trop lourde")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Image illisible")
    gps = parse_gps(request.headers.get("x-pv-gps"))
    if gps:
        w.set_gps(**gps)
    w.push_frame(img)
    i = w.info()
    return {"ok": True, "objets_en_observation": i["objets_en_observation"],
            "inconnus_en_observation": i["inconnus_en_observation"], "comparaison": i["comparaison"],
            "alertes_ouvertes": len(S.db.open_alerts_for_camera(cid))}


@app.post("/api/cameras/{cid}/position")
def push_position(cid: int, p: PositionIn, _: dict = Depends(need("camera_envoyer"))):
    """Position du véhicule qui porte la caméra : envoyée chaque seconde par le GPS du mini-PC embarqué."""
    w = S.workers.get(cid)
    if not w:
        raise HTTPException(404, "Caméra inconnue")
    if not valid_pos(p.lat, p.lon):
        raise HTTPException(400, "Position invalide")
    w.set_gps(p.lat, p.lon, p.acc, p.heading % 360 if p.heading is not None else None)
    return {"ok": True}


@app.get("/api/cameras/{cid}/stream.mjpg")
async def stream(cid: int):
    w = S.workers.get(cid)
    if not w:
        raise HTTPException(404, "Caméra inconnue")

    async def gen():
        while S.workers.get(cid) is w:  # le flux s'arrête quand le capteur est retiré
            jpg = w.render()
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.15)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/cameras/{cid}/snapshot.jpg")
def camera_snapshot(cid: int):
    w = S.workers.get(cid)
    jpg = w.render() if w else None
    if not jpg:
        raise HTTPException(404, "Pas d'image")
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ---------- Alertes ----------
class Decision(BaseModel):
    status: str
    note: str | None = None
    label_agent: str | None = None
    famille: str | None = None
    # Position du téléphone de l'agent au moment où il confirme ou retire le débris (sur place)
    lat: float | None = None
    lon: float | None = None
    acc: float | None = None


@app.get("/api/alerts")
def list_alerts(status: str | None = None, limit: int = 200):
    return S.db.alerts(status, limit)


@app.patch("/api/alerts/{aid}")
def decide(aid: str, d: Decision, u: dict = Depends(need("decider"))):
    if d.status not in STATUSES:
        raise HTTPException(400, f"Statut invalide : {d.status}")
    label = " ".join((d.label_agent or "").split())[:60] or None
    famille = (d.famille or "").strip() or None
    if famille and famille not in FAMILLE_IDS:
        raise HTTPException(400, f"Famille inconnue : {famille}")
    nouveau = False
    if label:
        n = S.db.nom_by_name(label)
        if n:
            label, famille = n["nom"], n["famille"]  # orthographe et famille du catalogue
        else:  # nom tapé librement : en attente de validation par l'administrateur
            S.db.add_nom(famille or "autre", label, "en_attente", u["full_name"])
            nouveau = True
    a = S.db.decide(aid, d.status, u["full_name"], d.note, label, famille)
    if not a:
        raise HTTPException(404, "Alerte inconnue")
    sur_place = d.status in ("confirme", "traite") and valid_pos(d.lat, d.lon)
    if sur_place:
        acc = round(d.acc, 1) if d.acc is not None and 0 <= d.acc < 10_000 else None
        a = S.db.set_found(aid, round(d.lat, 7), round(d.lon, 7), acc)
    S.bus.publish("alert", a)
    labels = {"confirme": "débris confirmé", "faux_positif": "faux positif", "traite": "débris retiré", "a_verifier": "remise à vérifier"}
    nom = f" — nommé « {label} »" if label else (f" — famille « {dict(FAMILLES)[famille]} »" if famille else "")
    if nouveau:
        nom += " (nouveau nom, en attente de validation)"
    if sur_place:
        nom += " — position relevée sur place" + (f" (±{a['found_prec']:.0f} m)" if a["found_prec"] is not None else "")
    log("decision", f"{aid} : {labels[d.status]}{nom} par {u['full_name']}", a["camera_id"], aid)
    return a


@app.post("/api/alerts/{aid}/prendre")
def take_alert(aid: str, u: dict = Depends(need("decider"))):
    """« J'y vais » : l'agent part vers le débris ; les autres téléphones le voient tout de suite."""
    a = S.db.alert(aid)
    if not a:
        raise HTTPException(404, "Alerte inconnue")
    if a["status"] not in ("a_verifier", "confirme"):
        raise HTTPException(409, "Cette alerte est déjà close")
    a = S.db.take(aid, u["full_name"])
    S.bus.publish("alert", a)
    log("decision", f"{aid} : {u['full_name']} part vers le débris", a["camera_id"], aid)
    return a


@app.get("/api/alerts/{aid}/image")
def alert_image(aid: str):
    p = SNAPSHOTS / f"{Path(aid).name}.jpg"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/alerts.csv")
def export_csv():
    buf = io.StringIO()
    rows = S.db.alerts(limit=10000)
    fields = ["id", "created_at", "camera_name", "zone", "kind", "level", "label", "label_agent", "conf",
              "x1", "y1", "x2", "y2", "status", "decided_by", "decided_at", "note",
              "lat", "lon", "pos_source", "pos_prec", "prise_par", "prise_at", "found_lat", "found_lon", "found_prec"]
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", delimiter=";")
    w.writeheader()
    w.writerows(rows)
    return Response("﻿" + buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=pistevision_alertes.csv"})


def model_classes() -> list[str]:
    return list(S.detector.names.values()) if S.detector else []


def learning_items(seuil: int) -> tuple[list[dict], dict]:
    """Une entrée par image de la file « à apprendre », avec la classe sous laquelle elle sera exportée.

    - débris connu confirmé sans nouveau nom : sa classe du modèle ;
    - nom du catalogue lié à une classe du modèle (Boulon → Bolt) : cette classe ;
    - nouveau nom validé : sa propre classe s'il a au moins `seuil` images, sinon « Corps étranger » ;
    - nom en attente de validation, ou famille seule : « Corps étranger » ;
    - faux positif : image sans étiquette (exemple négatif).
    """
    known = set(model_classes())
    fam = dict(FAMILLES)
    noms = {n["nom"]: n for n in S.db.noms()}
    items = []
    for a in S.db.learning_rows():
        neg = a["status"] == "faux_positif"
        n = noms.get(a["label_agent"]) if a["label_agent"] else None
        if neg:
            nom, statut, classe = "Faux positif", "negatif", None
        elif n:
            nom, statut, classe = n["nom"], n["statut"], n["classe"]
        elif a["label_agent"]:  # nom supprimé du catalogue entre-temps
            nom, statut, classe = a["label_agent"], "en_attente", None
        elif a["kind"] == "connu":
            nom, statut, classe = a["label"], "modele", a["label"]
        else:
            nom = fam.get(a["famille_agent"], "Objet inconnu non nommé")
            statut, classe = "famille", None
        for im in S.db.alert_images(a["id"]):
            items.append({"alert": a, "image": im, "nom": nom, "statut": statut, "classe": classe,
                          "famille": (n or {}).get("famille") or a["famille_agent"], "negatif": neg})
    counts: dict[str, int] = {}
    for it in items:
        if it["classe"] and it["statut"] == "officiel":
            counts[it["classe"]] = counts.get(it["classe"], 0) + 1
    for it in items:
        if it["negatif"]:
            it["export"] = None
        elif it["classe"] in known:
            it["export"] = it["classe"]
        elif it["classe"] and it["statut"] == "officiel" and counts.get(it["classe"], 0) >= seuil:
            it["export"] = it["classe"]
        else:
            it["export"] = FOREIGN_CLASS
    return items, counts


@app.get("/api/apprentissage")
def learning_summary():
    items, counts = learning_items(SEUIL_CLASSE)
    fam = dict(FAMILLES)
    par_nom: dict[str, dict] = {}
    for it in items:
        if it["negatif"]:
            continue
        e = par_nom.setdefault(it["nom"], {"nom": it["nom"], "famille": fam.get(it["famille"] or "", ""),
                                           "statut": it["statut"], "images": 0, "alertes": set(), "export": it["export"]})
        e["images"] += 1
        e["alertes"].add(it["alert"]["id"])
    rows = []
    for e in par_nom.values():
        e["alertes"] = len(e["alertes"])
        e["objectif"] = 0 if e["statut"] == "modele" or e["export"] in model_classes() else SEUIL_CLASSE
        rows.append(e)
    rows.sort(key=lambda e: (-e["images"], e["nom"]))
    pending = [{**n, "famille_nom": fam.get(n["famille"], n["famille"])} for n in S.db.noms() if n["statut"] == "en_attente"]
    pos = [it for it in items if not it["negatif"]]
    return {"images": len(items), "positives": len(pos), "negatives": len(items) - len(pos),
            "alertes": len({it["alert"]["id"] for it in items}), "seuil": SEUIL_CLASSE,
            "par_nom": rows, "en_attente": pending, "noms": sorted(par_nom)}


@app.get("/api/apprentissage.zip")
def learning_export(seuil: int = SEUIL_CLASSE, _: dict = Depends(need("decider"))):
    """File « à apprendre » au format YOLO : images brutes + étiquettes. Les faux positifs servent d'exemples négatifs."""
    items, _counts = learning_items(max(1, seuil))
    names = model_classes()
    for it in items:
        if it["export"] and it["export"] not in names and it["export"] != FOREIGN_CLASS:
            names.append(it["export"])
    if any(it["export"] == FOREIGN_CLASS for it in items):
        names.append(FOREIGN_CLASS)
    buf = io.BytesIO()
    recap: dict[tuple, int] = {}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for it in items:
            im = it["image"]
            p = RAW / Path(im["file"]).name
            if not p.exists():
                continue
            stem = Path(im["file"]).stem
            z.write(p, f"images/{stem}.jpg")
            label = ""
            if it["export"]:
                k = names.index(it["export"])
                W, H = im["frame_w"], im["frame_h"]
                cx, cy = (im["x1"] + im["x2"]) / 2 / W, (im["y1"] + im["y2"]) / 2 / H
                bw, bh = (im["x2"] - im["x1"]) / W, (im["y2"] - im["y1"]) / H
                label = f"{k} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
            z.writestr(f"labels/{stem}.txt", label)
            key = (it["nom"], it["famille"] or "", it["statut"], it["export"] or "(négatif)")
            recap[key] = recap.get(key, 0) + 1
        z.writestr("classes.txt", "\n".join(names) + "\n")
        out = io.StringIO()
        wr = csv.writer(out, delimiter=";")
        wr.writerow(["nom donné", "famille", "statut", "classe exportée", "images"])
        for (nom, famille, statut, export), n in sorted(recap.items(), key=lambda kv: -kv[1]):
            wr.writerow([nom, dict(FAMILLES).get(famille, famille), statut, export, n])
        z.writestr("noms.csv", "\ufeff" + out.getvalue())
        z.writestr("LISEZMOI.txt", "File « à apprendre » de PisteVision, format YOLO.\n"
                   "images/ : images brutes des alertes décidées par un agent (plusieurs images par alerte).\n"
                   "labels/ : une ligne « classe cx cy largeur hauteur » (coordonnées relatives) ; fichier vide = faux positif.\n"
                   "classes.txt : les classes du modèle, puis les nouveaux noms validés qui ont au moins "
                   f"{max(1, seuil)} images, puis « {FOREIGN_CLASS} ».\n"
                   f"« {FOREIGN_CLASS} » regroupe les objets confirmés qui n'ont pas encore assez d'images pour une classe à part,\n"
                   "les noms en attente de validation et les objets nommés seulement par leur famille.\n"
                   "noms.csv : d'où vient chaque classe (nom donné par l'agent, famille, statut, nombre d'images).\n"
                   "À vérifier avant le réentraînement : un cadre d'objet inconnu peut être approximatif.\n"
                   "Pour multiplier les images : python tools/augmenter_copier_coller.py <ce fichier .zip> <dossier de sortie>\n")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f"attachment; filename=pistevision_a_apprendre_{datetime.now():%Y%m%d}.zip"})


# ---------- Catalogue de noms ----------
class NomIn(BaseModel):
    famille: str
    nom: str
    statut: str = "officiel"


def clean_nom(body: NomIn) -> tuple[str, str, str]:
    nom = " ".join(body.nom.split())[:60]
    if not nom:
        raise HTTPException(400, "Nom vide")
    if body.famille not in FAMILLE_IDS:
        raise HTTPException(400, f"Famille inconnue : {body.famille}")
    if body.statut not in ("officiel", "en_attente"):
        raise HTTPException(400, "Statut invalide")
    return body.famille, nom, body.statut


@app.get("/api/noms")
def list_noms():
    return {"familles": [{"id": k, "nom": v} for k, v in FAMILLES], "noms": S.db.noms(),
            "corps_etranger": FOREIGN_CLASS, "seuil": SEUIL_CLASSE}


@app.post("/api/noms")
def add_nom(body: NomIn, u: dict = Depends(need("noms"))):
    famille, nom, _ = clean_nom(body)
    if S.db.nom_by_name(nom):
        raise HTTPException(409, f"« {nom} » existe déjà")
    n = S.db.add_nom(famille, nom, "officiel", u["full_name"])
    log("systeme", f"Nom ajouté au catalogue : « {nom} » ({dict(FAMILLES)[famille]}) par {u['full_name']}")
    return n


@app.patch("/api/noms/{nid}")
def edit_nom(nid: int, body: NomIn, u: dict = Depends(need("noms"))):
    famille, nom, statut = clean_nom(body)
    other = S.db.nom_by_name(nom)
    if other and other["id"] != nid:
        raise HTTPException(409, f"« {nom} » existe déjà : utilisez « Fusionner »")
    old = S.db.nom(nid)
    n = S.db.update_nom(nid, famille, nom, statut)
    if not n:
        raise HTTPException(404, "Nom inconnu")
    if old["statut"] == "en_attente" and statut == "officiel":
        log("systeme", f"Nom validé : « {nom} » ({dict(FAMILLES)[famille]}) par {u['full_name']}")
    return n


class MergeIn(BaseModel):
    vers: int


@app.post("/api/noms/{nid}/fusionner")
def merge_nom(nid: int, body: MergeIn, u: dict = Depends(need("noms"))):
    src, dst = S.db.nom(nid), S.db.nom(body.vers)
    if not src or not dst or src["id"] == dst["id"]:
        raise HTTPException(400, "Fusion impossible")
    S.db.merge_nom(nid, dst)
    log("systeme", f"« {src['nom']} » fusionné dans « {dst['nom']} » par {u['full_name']}")
    return dst


@app.delete("/api/noms/{nid}")
def delete_nom(nid: int, u: dict = Depends(need("noms"))):
    n = S.db.nom(nid)
    if not n:
        raise HTTPException(404, "Nom inconnu")
    if S.db.alerts_with_label(n["nom"]):
        raise HTTPException(409, "Ce nom est déjà utilisé par des alertes : fusionnez-le plutôt dans un autre nom")
    S.db.delete_nom(nid)
    return {"ok": True}


@app.get("/api/stats")
def stats():
    hours = sum(w.online_s for w in S.workers.values()) / 3600
    return S.db.stats(S.started_iso, hours)


# ---------- Statistiques annuelles ----------
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]


def jma(iso: str) -> str:
    return f"{iso[8:10]}/{iso[5:7]}/{iso[:4]}"


def annual(annee: int | None, base: str) -> dict:
    if base not in ("detectes", "confirmes"):
        raise HTTPException(400, "base : detectes ou confirmes")
    annee = annee or datetime.now().year
    if not 2000 <= annee <= 2100:
        raise HTTPException(400, "Année invalide")
    d = S.db.annual_stats(annee, base)
    fam = dict(FAMILLES)
    for t in d["classement"]:
        t["famille_nom"] = fam.get(t["famille"] or "", "Non classé")
    for f in d["par_famille"]:
        f["nom"] = fam.get(f["famille"], "Non classé")
    return d


@app.get("/api/stats/annee")
def annual_stats(annee: int | None = None, base: str = "detectes"):
    return annual(annee, base)


@app.get("/api/stats/annee.csv")
def annual_stats_csv(annee: int | None = None, base: str = "detectes"):
    d = annual(annee, base)
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    w.writerow([f"Bilan PisteVision {d['annee']}",
                "débris confirmés par un agent" if base == "confirmes" else "alertes hors faux positifs"])
    w.writerow(["Rang", "Débris", "Famille", "Nombre", "Part (%)", "Dont urgentes", "Mois le plus fréquent",
                "Première fois", "Dernière fois"] + [m.capitalize() for m in MOIS])
    for i, t in enumerate(d["classement"], 1):
        w.writerow([i, t["nom"], t["famille_nom"], t["n"], round(t["part"] * 100, 1), t["urgent"],
                    MOIS[t["mois_pic"] - 1], jma(t["premier"]), jma(t["dernier"])] + t["mois"])
    if d["inconnus_non_nommes"]:
        w.writerow(["", "Objets inconnus non nommés", "", d["inconnus_non_nommes"]])
    w.writerow(["", "Total", "", d["total"]])
    return Response("\ufeff" + buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=pistevision_bilan_{d['annee']}.csv"})


def year_report() -> None:
    """Au premier passage de la nouvelle année, inscrit au journal le bilan de l'année écoulée (une seule fois)."""
    year = datetime.now().year - 1
    prefix = f"Bilan de l'année {year}"
    if S.db.has_event(prefix) or year not in S.db.alert_years():
        return
    d = S.db.annual_stats(year, "detectes")
    if d["top"]:
        t = d["top"]
        msg = (f"{prefix} : {d['total']} débris détectés ; le plus rencontré : {t['nom']} "
               f"({t['n']} fois, {round(t['part'] * 100)} %)")
    else:
        msg = f"{prefix} : {d['total']} débris détectés"
    log("systeme", msg)


async def year_report_loop() -> None:
    while True:
        try:
            year_report()
        except Exception as e:  # le bilan ne doit jamais arrêter la station
            print("Bilan annuel :", e)
        await asyncio.sleep(3600)


@app.get("/api/events")
def recent_events(limit: int = 100):
    return S.db.events(limit)


@app.get("/api/stream")
async def sse():
    q: asyncio.Queue = asyncio.Queue()
    S.bus.queues.add(q)

    async def gen():
        try:
            yield "event: hello\ndata: {}\n\n"
            while True:
                try:
                    yield await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            S.bus.queues.discard(q)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ---------- Analyse ponctuelle (image de drone, photo d'agent) ----------
@app.post("/api/detect")
async def detect(file: UploadFile = File(...), tiles: int = 1, _: dict = Depends(need("analyser"))):
    if S.detector is None:
        raise HTTPException(503, "Modèle non chargé")
    data = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Image illisible")
    dets = S.detector.detect(img, tiles=max(1, min(tiles, 4)))
    ok, buf = cv2.imencode(".jpg", draw(img, dets))
    return {
        "detections": [d.to_dict() for d in dets],
        "latence_ms": round(S.detector.last_latency_ms, 1),
        "image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(),
        "taille": [img.shape[1], img.shape[0]],
    }


# ---------- Analyse d'une vidéo importée (ronde filmée, vidéo de drone) ----------
@app.post("/api/detect-video")
async def detect_video(file: UploadFile = File(...), tiles: int = 1, fps: float = 2.0,
                       u: dict = Depends(need("analyser"))):
    if S.videos is None:
        raise HTTPException(503, "Modèle non chargé")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, "Format non pris en charge : MP4, MOV, AVI, MKV, WEBM, M4V ou 3GP")
    if S.videos.busy():
        raise HTTPException(409, "Une vidéo est déjà en cours d'analyse : attendez la fin ou annulez-la")
    tmp = RUNTIME / "videos" / f"import_{uuid4().hex}{ext}"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with tmp.open("wb") as fh:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_VIDEO_BYTES:
                fh.close()
                tmp.unlink(missing_ok=True)
                raise HTTPException(413, f"Vidéo trop lourde (maximum {MAX_VIDEO_BYTES // (1024 * 1024)} Mo)")
            fh.write(chunk)
    job = S.videos.start(tmp, file.filename or "video", max(0.5, min(fps, 8.0)), max(1, min(tiles, 3)))
    log("systeme", f"Analyse vidéo lancée par {u['full_name']} : {job.name}")
    return job.summary()


@app.get("/api/detect-video/{jid}")
def detect_video_status(jid: str, cadres: bool = False, _: dict = Depends(need("analyser"))):
    job = S.videos.jobs.get(jid) if S.videos else None
    if not job:
        raise HTTPException(404, "Analyse introuvable")
    return job.summary(with_frames=cadres and job.status in ("termine", "annule"))


@app.post("/api/detect-video/{jid}/annuler")
def detect_video_cancel(jid: str, _: dict = Depends(need("analyser"))):
    if not (S.videos and S.videos.cancel(jid)):
        raise HTTPException(404, "Aucune analyse en cours avec cet identifiant")
    return {"ok": True}


@app.get("/api/detect-video/{jid}/{n}.jpg")
def detect_video_image(jid: str, n: int, _: dict = Depends(need("analyser"))):
    job = S.videos.jobs.get(jid) if S.videos else None
    f = job.out_dir / f"{n}.jpg" if job else None
    if not f or not f.exists():
        raise HTTPException(404, "Image introuvable")
    return FileResponse(f, media_type="image/jpeg")


@app.get("/agent", include_in_schema=False)
def agent_page():
    return RedirectResponse("/agent.html")


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
