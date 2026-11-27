"""Lecture d'une caméra en continu et analyse en temps réel.

Chaque caméra a deux fils d'exécution :
- un lecteur qui récupère les images au rythme de la caméra et ne garde que la
  plus récente (on analyse toujours le présent, jamais un retard accumulé) ;
- un analyseur qui passe la dernière image au détecteur `proc_fps` fois par
  seconde, puis à la confirmation temporelle.
Si la caméra se coupe, le lecteur se reconnecte tout seul et l'état passe
« hors ligne » : en surveillance 24 h/24, une caméra muette est une alerte.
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


class CameraWorker:
    def __init__(self, cam: dict, detector: YoloOnnxDetector | None, settings: dict,
                 on_confirmed: Callable[["CameraWorker", Track, np.ndarray], None],
                 on_status: Callable[["CameraWorker", str], None],
                 on_still_seen: Callable[["CameraWorker", Track], None]):
        self.cam = cam
        self.detector = detector
        self.proc_fps = settings["proc_fps"]
        self.tracker = TemporalConfirmer(confirm_s=settings["confirm_s"], forget_s=settings["forget_s"],
                                         proc_fps=self.proc_fps)
        self.on_confirmed, self.on_status, self.on_still_seen = on_confirmed, on_status, on_still_seen
        self.is_file = not cam["source"].isdigit() and "://" not in cam["source"]
        self.status = "connexion"
        self.frame: np.ndarray | None = None
        self.frame_ts = 0.0
        self.tracks: list[Track] = []
        self.latency_ms = 0.0
        self.processed = 0
        self.measured_fps = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=self._read_loop, daemon=True),
                         threading.Thread(target=self._process_loop, daemon=True)]

    @property
    def id(self) -> int:
        return self.cam["id"]

    def start(self) -> None:
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()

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
        while not self._stop.is_set():
            t0 = time.time()
            with self._lock:
                frame, ts = self.frame, self.frame_ts
            if frame is not None and ts != last_ts and self.detector is not None:
                last_ts = ts
                if time.time() - ts > 5:
                    self._set_status("hors_ligne")
                dets = self.detector.detect(frame, tiles=int(self.cam.get("tiles") or 1))
                tracks, confirmed = self.tracker.update(dets, ts, frame.shape[1], frame.shape[0])
                with self._lock:
                    self.tracks = list(tracks)
                    self.latency_ms = (time.time() - t0) * 1000
                for t in confirmed:
                    self.on_confirmed(self, t, frame)
                for t in tracks:
                    if t.alert_id and t.last_seen == ts and self.processed % 20 == 0:
                        self.on_still_seen(self, t)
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
            tracks = list(self.tracks)
            ts = self.frame_ts
        for t in tracks:
            if time.time() - t.last_seen > 1.0:
                continue
            x1, y1, x2, y2 = map(int, t.box)
            if t.alerted:
                color, text = (40, 40, 220), f"ALERTE {t.alert_id or ''} {t.label}"
            else:
                color, text = (36, 155, 233), f"{t.label} {t.best_conf:.2f} - observation {t.last_seen - t.first_seen:.1f}s"
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(img, text, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        banner = f"{self.cam['name']} | {self.cam['zone']} | {datetime.fromtimestamp(ts):%H:%M:%S} | {self.measured_fps:.1f} img/s analysees"
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (49, 36, 23), -1)
        cv2.putText(img, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None

    def info(self) -> dict:
        return {
            **self.cam,
            "status": self.status,
            "latence_ms": round(self.latency_ms, 1),
            "fps_analyse": round(self.measured_fps, 2),
            "images_analysees": self.processed,
            "derniere_image": datetime.fromtimestamp(self.frame_ts).isoformat(timespec="seconds") if self.frame_ts else None,
            "objets_en_observation": sum(1 for t in self.tracks if not t.alerted and time.time() - t.last_seen < 1.5),
            "source_type": "fichier (test)" if self.is_file else ("webcam" if self.cam["source"].isdigit() else "flux réseau"),
        }
