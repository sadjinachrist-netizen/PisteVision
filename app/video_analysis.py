"""Analyse d'une vidéo importée (ronde filmée, vidéo de drone, enregistrement d'agent).

La vidéo est lue dans un fil d'exécution à part : on garde quelques images par seconde,
on y cherche les débris avec le même modèle que les caméras, puis on regroupe les
détections d'un même objet sur des images voisines (même classe, cadres qui se recouvrent).
Le résultat donne, pour chaque débris, le moment où il apparaît, sa meilleure confiance
et une image annotée ; et, pour le lecteur du tableau de bord, les cadres image par image.
"""
from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .detector import Detection, YoloOnnxDetector, draw
from .tracker import iou

GAP_S = 1.5          # au-delà, un objet qui réapparaît compte comme un nouveau passage
MIN_HITS = 2         # un objet vu sur une seule image n'est gardé que s'il est très sûr
SURE_CONF = 0.6
MAX_JOBS = 5         # analyses gardées en mémoire (les plus anciennes sont effacées)
THUMB_W = 640


@dataclass
class _Track:
    label: str
    box: tuple[float, float, float, float]
    first_t: float
    last_t: float
    hits: int = 1
    best_conf: float = 0.0
    best_t: float = 0.0
    best_img: np.ndarray | None = None
    best_box: tuple[float, float, float, float] = (0, 0, 0, 0)


@dataclass
class VideoJob:
    id: str
    name: str
    path: Path
    out_dir: Path
    fps_target: float
    tiles: int
    status: str = "attente"          # attente → analyse → termine | erreur | annule
    error: str = ""
    progress: float = 0.0
    duration_s: float = 0.0
    size: tuple[int, int] = (0, 0)
    frames_done: int = 0
    started: float = field(default_factory=time.time)
    elapsed_s: float = 0.0
    objects: list[dict] = field(default_factory=list)
    frames: list[dict] = field(default_factory=list)
    _cancel: threading.Event = field(default_factory=threading.Event)

    def summary(self, with_frames: bool = False) -> dict:
        d = {
            "id": self.id, "nom": self.name, "statut": self.status, "erreur": self.error,
            "progression": round(self.progress, 3), "duree_s": round(self.duration_s, 1),
            "taille": list(self.size), "images_analysees": self.frames_done,
            "images_par_seconde": self.fps_target, "tuiles": self.tiles,
            "temps_s": round(self.elapsed_s or (time.time() - self.started), 1),
            "objets": self.objects,
        }
        if with_frames:
            d["cadres"] = self.frames
        return d


class VideoAnalyzer:
    def __init__(self, detector: YoloOnnxDetector, root: Path):
        self.detector = detector
        self.root = root
        self.jobs: dict[str, VideoJob] = {}
        self._lock = threading.Lock()

    def busy(self) -> bool:
        return any(j.status in ("attente", "analyse") for j in self.jobs.values())

    def start(self, src: Path, name: str, fps_target: float, tiles: int) -> VideoJob:
        jid = uuid4().hex[:12]
        job = VideoJob(jid, name, src, self.root / jid, fps_target, tiles)
        job.out_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.jobs[jid] = job
            self._prune()
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def cancel(self, jid: str) -> bool:
        job = self.jobs.get(jid)
        if not job or job.status not in ("attente", "analyse"):
            return False
        job._cancel.set()
        return True

    def _prune(self) -> None:
        old = sorted(self.jobs.values(), key=lambda j: j.started)[:-MAX_JOBS]
        for j in old:
            if j.status in ("attente", "analyse"):
                continue
            shutil.rmtree(j.out_dir, ignore_errors=True)
            self.jobs.pop(j.id, None)

    # ------------------------------------------------------------------ analyse
    def _run(self, job: VideoJob) -> None:
        cap = cv2.VideoCapture(str(job.path))
        try:
            if not cap.isOpened():
                raise ValueError("Vidéo illisible (format non pris en charge)")
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
            if not 1 <= src_fps <= 240:
                src_fps = 30.0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            job.duration_s = n / src_fps if n > 0 else 0.0
            job.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            step = max(1, round(src_fps / job.fps_target))
            job.status = "analyse"
            tracks: list[_Track] = []
            done: list[_Track] = []
            idx = 0
            while not job._cancel.is_set():
                ok = cap.grab()
                if not ok:
                    break
                if idx % step == 0:
                    ok, img = cap.retrieve()
                    if ok and img is not None:
                        t = idx / src_fps
                        if job.size == (0, 0):
                            job.size = (img.shape[1], img.shape[0])
                        dets = self.detector.detect(img, tiles=job.tiles)
                        if dets:
                            job.frames.append({"t": round(t, 2), "d": [_small(d) for d in dets]})
                        self._match(tracks, done, dets, t, img)
                        job.frames_done += 1
                        if n > 0:
                            job.progress = min(0.99, idx / n)
                idx += 1
            if job.duration_s == 0:
                job.duration_s = idx / src_fps
            done.extend(tracks)
            job.objects = self._export(job, done)
            job.progress = 1.0
            job.status = "annule" if job._cancel.is_set() else "termine"
        except Exception as e:  # noqa: BLE001 — l'erreur est montrée à l'agent
            job.status, job.error = "erreur", str(e)
        finally:
            cap.release()
            job.elapsed_s = time.time() - job.started
            job.path.unlink(missing_ok=True)   # la vidéo n'est pas conservée sur la station

    @staticmethod
    def _match(tracks: list[_Track], done: list[_Track], dets: list[Detection], t: float, img: np.ndarray) -> None:
        for tr in [tr for tr in tracks if t - tr.last_t > GAP_S]:
            tracks.remove(tr)
            done.append(tr)
        free = list(tracks)
        for d in sorted(dets, key=lambda d: -d.conf):
            best, best_iou = None, 0.0
            for tr in free:
                if tr.label != d.label:
                    continue
                o = iou(tr.box, d.box)
                if o > best_iou:
                    best, best_iou = tr, o
            if best is None or best_iou < 0.15:
                best = _Track(d.label, d.box, t, t)
                tracks.append(best)
            else:
                free.remove(best)
                best.hits += 1
            best.box, best.last_t = d.box, t
            if d.conf > best.best_conf:
                best.best_conf, best.best_t, best.best_box = d.conf, t, d.box
                best.best_img = draw(img, [d])

    def _export(self, job: VideoJob, tracks: list[_Track]) -> list[dict]:
        keep = [tr for tr in tracks if tr.hits >= MIN_HITS or tr.best_conf >= SURE_CONF]
        keep.sort(key=lambda tr: tr.first_t)
        out = []
        for i, tr in enumerate(keep, 1):
            img = tr.best_img
            if img is not None and img.shape[1] > THUMB_W:
                img = cv2.resize(img, (THUMB_W, round(img.shape[0] * THUMB_W / img.shape[1])))
            if img is not None:
                cv2.imwrite(str(job.out_dir / f"{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            out.append({
                "n": i, "objet": tr.label, "confiance": round(tr.best_conf, 3),
                "debut_s": round(tr.first_t, 2), "fin_s": round(tr.last_t, 2), "meilleur_s": round(tr.best_t, 2),
                "vu": tr.hits, "urgent": tr.best_conf >= SURE_CONF,
                "boite": [round(v, 1) for v in tr.best_box],
            })
        return out


def _small(d: Detection) -> list:
    return [round(d.x1), round(d.y1), round(d.x2), round(d.y2), d.label, round(d.conf, 2)]
