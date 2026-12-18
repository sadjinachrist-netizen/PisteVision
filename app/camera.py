"""Lecture d'une caméra en continu et analyse en temps réel.

Deux façons de recevoir les images :
- la station lit elle-même la source (caméra IP RTSP/HTTP, webcam, fichier de test) :
  un fil lecteur ne garde que l'image la plus récente (on analyse toujours le
  présent, jamais un retard accumulé) et se reconnecte tout seul ;
- « navigateur » : un téléphone ouvre la page Caméra et envoie ses images par
  internet (c'est ce qui permet d'utiliser la station hébergée en ligne).

Un fil analyseur passe la dernière image au détecteur `proc_fps` fois par seconde,
puis à deux confirmations temporelles : débris connus (YOLO) et objets inconnus
(comparaison avec la piste propre). Une caméra muette passe « hors ligne » : en
surveillance 24 h/24, c'est une alerte.
"""
from __future__ import annotations

import sys
import threading
import time
from datetime import datetime
from typing import Callable

import cv2
import numpy as np

from .detector import YoloOnnxDetector
from .tracker import TemporalConfirmer, Track
from .unknown import ChangeDetector, only_unknown

PUSH_PREFIX = "navigateur"
GPS_MAX_AGE_S = 15  # au-delà, la position du véhicule n'est plus considérée comme actuelle


def open_source(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        # Sous Windows, le pilote par défaut (MSMF) décode mal les caméras virtuelles comme iVCam
        # (image grise ou en bandes) : on passe par DirectShow, puis on retombe sur le pilote par défaut.
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(int(source))
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def source_type(source: str) -> str:
    if source.startswith(PUSH_PREFIX):
        return "téléphone (navigateur)"
    if source.isdigit():
        return "webcam"
    return "flux réseau" if "://" in source else "fichier (test)"


class CameraWorker:
    def __init__(self, cam: dict, detector: YoloOnnxDetector | None, settings: dict,
                 on_confirmed: Callable[["CameraWorker", Track, np.ndarray, str], None],
                 on_status: Callable[["CameraWorker", str], None],
                 on_still_seen: Callable[["CameraWorker", Track, np.ndarray], None]):
        self.cam = cam
        self.detector = detector
        self.proc_fps = settings["proc_fps"]
        self.tracker = TemporalConfirmer(confirm_s=settings["confirm_s"], forget_s=settings["forget_s"],
                                         proc_fps=self.proc_fps)
        self.unknown_enabled = bool(cam.get("unknown", 1))
        self.changes = ChangeDetector()
        self.unknown_tracker = TemporalConfirmer(confirm_s=settings["unknown_confirm_s"], forget_s=settings["forget_s"],
                                                 proc_fps=self.proc_fps)
        self.on_confirmed, self.on_status, self.on_still_seen = on_confirmed, on_status, on_still_seen
        src = cam["source"]
        self.is_push = src.startswith(PUSH_PREFIX)
        self.is_file = not self.is_push and not src.isdigit() and "://" not in src
        self.status = "attente" if self.is_push else "connexion"
        self.frame: np.ndarray | None = None
        self.frame_ts = 0.0
        self.tracks: list[Track] = []
        self.unknown_tracks: list[Track] = []
        self.latency_ms = 0.0
        self.processed = 0
        self.measured_fps = 0.0
        self.online_s = 0.0  # temps passé en ligne (sert au calcul des fausses alertes par heure)
        self.gps: dict | None = None  # dernière position du véhicule (caméra embarquée)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._recal = threading.Event()
        loops = [self._process_loop] if self.is_push else [self._read_loop, self._process_loop]
        self._threads = [threading.Thread(target=f, daemon=True) for f in loops]

    @property
    def id(self) -> int:
        return self.cam["id"]

    def start(self) -> None:
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()

    def recalibrate(self) -> None:
        """L'agent montre la piste propre : on reprend la référence de la comparaison d'images."""
        self._recal.set()

    def push_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self.frame, self.frame_ts = frame, time.time()
        self._set_status("en_ligne")

    def set_gps(self, lat: float, lon: float, acc: float | None = None, heading: float | None = None) -> None:
        """Position du véhicule qui porte la caméra (GPS USB du mini-PC, ou téléphone en démonstration)."""
        self.gps = {"lat": lat, "lon": lon, "acc": acc, "heading": heading, "ts": time.time()}

    def position(self, range_m: float) -> dict:
        """Où chercher le débris au moment de l'alerte.

        Caméra embarquée : le débris est dans le champ de la caméra, donc à moins de `range_m`
        mètres du véhicule ; la précision annoncée additionne cette portée et l'erreur du GPS.
        Caméra fixe : position saisie à l'installation. Sinon : aucune position (zone seulement).
        """
        g = self.gps
        if g and time.time() - g["ts"] <= GPS_MAX_AGE_S:
            return {"lat": round(g["lat"], 7), "lon": round(g["lon"], 7), "pos_source": "vehicule",
                    "pos_prec": round(range_m + (g["acc"] or 0), 1)}
        if self.cam.get("lat") is not None and self.cam.get("lon") is not None:
            return {"lat": self.cam["lat"], "lon": self.cam["lon"], "pos_source": "camera", "pos_prec": None}
        return {}

    def _set_status(self, status: str) -> None:
        if status != self.status:
            self.status = status
            self.on_status(self, status)

    def _read_loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            cap = open_source(self.cam["source"])
            if not cap.isOpened():
                self._set_status("hors_ligne")
                time.sleep(backoff)
                backoff = min(backoff * 2, 15)
                continue
            backoff = 1.0
            file_dt = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 25) if self.is_file else 0
            failures = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if self.is_file and failures < 3:  # fichier de test : on reboucle comme un flux continu
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    if failures > 25:
                        break
                    time.sleep(0.04)
                    continue
                failures = 0
                with self._lock:
                    self.frame, self.frame_ts = frame, time.time()
                self._set_status("en_ligne")
                if file_dt:
                    time.sleep(file_dt)
            cap.release()
            if not self._stop.is_set():
                self._set_status("hors_ligne")
                time.sleep(backoff)

    def _process_loop(self) -> None:
        period = 1.0 / self.proc_fps
        last_ts, t_window, n_window = 0.0, time.time(), 0
        last_tick = time.time()
        while not self._stop.is_set():
            t0 = time.time()
            if self.status == "en_ligne":
                self.online_s += t0 - last_tick
            last_tick = t0
            if self._recal.is_set():
                self._recal.clear()
                self.changes.reset()
                self.unknown_tracker.tracks = []
            with self._lock:
                frame, ts = self.frame, self.frame_ts
            if frame is not None and time.time() - ts > 5 and self.status == "en_ligne":
                self._set_status("hors_ligne")
            if frame is not None and ts != last_ts and self.detector is not None:
                last_ts = ts
                dets = self.detector.detect(frame, tiles=int(self.cam.get("tiles") or 1))
                tracks, confirmed = self.tracker.update(dets, ts, frame.shape[1], frame.shape[0])
                u_tracks, u_confirmed = [], []
                if self.unknown_enabled:
                    changes = only_unknown(self.changes.update(frame, ts), dets)
                    # Un objet inconnu qui chevauche un débris connu déjà suivi n'est pas signalé deux fois.
                    changes = only_unknown(changes, [_as_det(t) for t in tracks])
                    u_tracks, u_confirmed = self.unknown_tracker.update(changes, ts, frame.shape[1], frame.shape[0])
                with self._lock:
                    self.tracks = list(tracks)
                    self.unknown_tracks = list(u_tracks)
                    self.latency_ms = (time.time() - t0) * 1000
                for t in confirmed:
                    self.on_confirmed(self, t, frame, "connu")
                for t in u_confirmed:
                    self.on_confirmed(self, t, frame, "inconnu")
                for t in list(tracks) + list(u_tracks):
                    if t.alert_id and t.last_seen == ts:  # le rappel limite lui-même sa fréquence
                        self.on_still_seen(self, t, frame)
                self.processed += 1
                n_window += 1
            if time.time() - t_window >= 2:
                self.measured_fps = n_window / (time.time() - t_window)
                t_window, n_window = time.time(), 0
            time.sleep(max(0.0, period - (time.time() - t0)))

    def render(self) -> bytes | None:
        """Image courante annotée (pour le flux MJPEG du tableau de bord)."""
        with self._lock:
            if self.frame is None:
                return None
            img = self.frame.copy()
            tracks = [(t, False) for t in self.tracks] + [(t, True) for t in self.unknown_tracks]
            ts = self.frame_ts
        for t, unknown in tracks:
            if time.time() - t.last_seen > 1.0:
                continue
            x1, y1, x2, y2 = map(int, t.box)
            if t.alerted:
                color = (210, 120, 30) if unknown else (40, 40, 220)
                text = f"ALERTE {t.alert_id or ''} {t.label}"
            else:
                color = (200, 170, 60) if unknown else (36, 155, 233)
                text = f"{t.label} - observation {t.last_seen - t.first_seen:.1f}s" if unknown \
                    else f"{t.label} {t.best_conf:.2f} - observation {t.last_seen - t.first_seen:.1f}s"
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(img, text, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        state = {"calibrage": "calibrage piste propre", "perturbe": "image perturbee", "actif": ""}[self.changes.state] \
            if self.unknown_enabled else ""
        banner = (f"{self.cam['name']} | {self.cam['zone']} | {datetime.fromtimestamp(ts):%H:%M:%S} | "
                  f"{self.measured_fps:.1f} img/s analysees" + (f" | {state}" if state else ""))
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (51, 31, 11), -1)
        cv2.putText(img, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None

    def info(self) -> dict:
        now = time.time()
        return {
            **self.cam,
            "status": self.status,
            "latence_ms": round(self.latency_ms, 1),
            "fps_analyse": round(self.measured_fps, 2),
            "images_analysees": self.processed,
            "derniere_image": datetime.fromtimestamp(self.frame_ts).isoformat(timespec="seconds") if self.frame_ts else None,
            "objets_en_observation": sum(1 for t in self.tracks if not t.alerted and now - t.last_seen < 1.5),
            "inconnus_en_observation": sum(1 for t in self.unknown_tracks if not t.alerted and now - t.last_seen < 1.5),
            "comparaison": self.changes.info() if self.unknown_enabled else None,
            "source_type": source_type(self.cam["source"]),
            "heures_en_ligne": round(self.online_s / 3600, 3),
            "gps": {k: v for k, v in self.gps.items() if k != "ts"} | {"age_s": round(now - self.gps["ts"], 1)}
            if self.gps and now - self.gps["ts"] <= GPS_MAX_AGE_S else None,
        }


def _as_det(t: Track):
    from .detector import Detection
    return Detection(*t.box, t.best_conf, 0, t.label)
