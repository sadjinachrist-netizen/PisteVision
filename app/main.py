"""PisteVision — serveur de la station au sol.

Lance :  uvicorn app.main:app --host 0.0.0.0 --port 8000 --timeout-graceful-shutdown 2
Puis ouvre http://localhost:8000
"""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .camera import CameraWorker
from .db import STATUSES, Database, now_iso
from .detector import YoloOnnxDetector, draw
from .tracker import Track, iou

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = Path(os.getenv("PV_RUNTIME", ROOT / "runtime"))
SNAPSHOTS = RUNTIME / "snapshots"
MODEL_PATH = Path(os.getenv("PV_MODEL", ROOT / "models" / "pistevision_yolov8n.onnx"))
SETTINGS = {
    "conf": float(os.getenv("PV_CONF", 0.35)),
    "proc_fps": float(os.getenv("PV_FPS", 4)),
    "confirm_s": float(os.getenv("PV_CONFIRM_S", 2.0)),
    "forget_s": float(os.getenv("PV_FORGET_S", 3.0)),
}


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
    workers: dict[int, CameraWorker] = {}
    bus = Broadcaster()
    started = time.time()


S = State()


def log(type_: str, message: str, camera_id: int | None = None, alert_id: str | None = None) -> None:
    S.bus.publish("event", S.db.log(type_, message, camera_id, alert_id))


def on_confirmed(w: CameraWorker, t: Track, frame: np.ndarray) -> None:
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
    snap = frame.copy()
    x1, y1, x2, y2 = map(int, t.box)
    cv2.rectangle(snap, (x1, y1), (x2, y2), (40, 40, 220), 3)
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SNAPSHOTS / f"{aid}.jpg"), snap, [cv2.IMWRITE_JPEG_QUALITY, 85])
    ts = now_iso()
    alert = S.db.add_alert({
        "id": aid, "camera_id": w.id, "camera_name": w.cam["name"], "zone": w.cam["zone"],
        "label": t.label, "conf": round(t.best_conf, 3),
        "x1": round(t.box[0], 1), "y1": round(t.box[1], 1), "x2": round(t.box[2], 1), "y2": round(t.box[3], 1),
        "frame_w": frame.shape[1], "frame_h": frame.shape[0], "snapshot": f"{aid}.jpg",
        "created_at": ts, "last_seen_at": ts,
    })
    S.bus.publish("alert", alert)
    log("alerte", f"{aid} : {t.label} ({t.best_conf:.0%}) immobile depuis {t.last_seen - t.first_seen:.1f} s — vérification requise",
        w.id, aid)


def on_status(w: CameraWorker, status: str) -> None:
    S.bus.publish("camera", w.info())
    if status == "hors_ligne":
        log("panne", f"{w.cam['name']} ne répond plus — zone {w.cam['zone']} non surveillée", w.id)
    elif status == "en_ligne":
        log("systeme", f"{w.cam['name']} en ligne", w.id)


def on_still_seen(w: CameraWorker, t: Track) -> None:
    if t.alert_id:
        S.db.touch_alert(t.alert_id)


def start_worker(cam: dict) -> None:
    w = CameraWorker(cam, S.detector, SETTINGS, on_confirmed, on_status, on_still_seen)
    S.workers[cam["id"]] = w
    w.start()


@asynccontextmanager
async def lifespan(app: FastAPI):
    S.bus.loop = asyncio.get_running_loop()
    S.db = Database(RUNTIME / "pistevision.db")
    if MODEL_PATH.exists():
        S.detector = YoloOnnxDetector(str(MODEL_PATH), conf=SETTINGS["conf"])
        log("systeme", f"Modèle chargé : {MODEL_PATH.name} ({len(S.detector.names)} classes)")
    else:
        log("panne", f"Modèle introuvable : {MODEL_PATH} — aucune détection possible")
    for cam in S.db.cameras():
        if cam["enabled"]:
            start_worker(cam)
    yield
    for w in S.workers.values():
        w.stop()


app = FastAPI(title="PisteVision", version="0.1.0", lifespan=lifespan)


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


@app.get("/api/cameras")
def list_cameras():
    return [S.workers[c["id"]].info() if c["id"] in S.workers else {**c, "status": "arretee"} for c in S.db.cameras()]


@app.post("/api/cameras")
def add_camera(c: CameraIn):
    # Deux capteurs sur la même source se disputent la caméra (images noires ou brouillées).
    used = next((x for x in S.db.cameras() if x["source"] == c.source.strip()), None)
    if used:
        raise HTTPException(409, f"Cette source est déjà utilisée par « {used['name']} ». Retirez ce capteur d'abord.")
    cam = S.db.add_camera(c.name, c.zone, c.source.strip(), c.sensor, max(1, min(c.tiles, 4)))
    start_worker(cam)
    log("systeme", f"Caméra ajoutée : {cam['name']} ({cam['zone']})", cam["id"])
    return cam


@app.delete("/api/cameras/{cid}")
def delete_camera(cid: int):
    w = S.workers.pop(cid, None)
    if w:
        w.stop()
    S.db.delete_camera(cid)
    log("systeme", f"Caméra {cid} retirée", cid)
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
            await asyncio.sleep(0.1)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


# ---------- Alertes ----------
class Decision(BaseModel):
    status: str
    decided_by: str | None = None
    note: str | None = None


@app.get("/api/alerts")
def list_alerts(status: str | None = None, limit: int = 200):
    return S.db.alerts(status, limit)


@app.patch("/api/alerts/{aid}")
def decide(aid: str, d: Decision):
    if d.status not in STATUSES:
        raise HTTPException(400, f"Statut invalide : {d.status}")
    a = S.db.decide(aid, d.status, d.decided_by, d.note)
    if not a:
        raise HTTPException(404, "Alerte inconnue")
    S.bus.publish("alert", a)
    labels = {"confirme": "débris confirmé", "faux_positif": "faux positif", "traite": "débris retiré", "a_verifier": "remise à vérifier"}
    log("decision", f"{aid} : {labels[d.status]}" + (f" par {d.decided_by}" if d.decided_by else ""), a["camera_id"], aid)
    return a


@app.get("/api/alerts/{aid}/image")
def alert_image(aid: str):
    p = SNAPSHOTS / f"{aid}.jpg"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/alerts.csv")
def export_csv():
    buf = io.StringIO()
    rows = S.db.alerts(limit=10000)
    fields = ["id", "created_at", "camera_name", "zone", "label", "conf", "x1", "y1", "x2", "y2", "status", "decided_by", "decided_at", "note"]
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", delimiter=";")
    w.writeheader()
    w.writerows(rows)
    return Response("﻿" + buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=pistevision_alertes.csv"})


@app.get("/api/stats")
def stats():
    return S.db.stats()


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
async def detect(file: UploadFile = File(...), tiles: int = 1):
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


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
