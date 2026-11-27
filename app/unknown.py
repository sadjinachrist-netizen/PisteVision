"""Brique 1 : repérer ce qui est nouveau sur la piste, même si le modèle ne le connaît pas.

YOLO ne voit que les 31 classes qu'il a apprises : une bague ou une montre posée
sur la piste ne déclenche rien. Nos caméras étant fixes, on garde pour chacune
une image de référence de la piste propre et on compare chaque nouvelle image à
cette référence. Une zone qui a changé et reste immobile (confirmation
temporelle, comme pour YOLO) signale un « objet inconnu ».

Parades contre les fausses alertes :
- lumière qui varie : l'image est normalisée en luminosité avant comparaison et la
  référence se met à jour lentement, seulement là où rien n'a changé ;
- caméra déplacée ou éblouie (changement sur une grande partie de l'image) :
  on ne signale rien et la référence est recalée automatiquement ;
- oiseaux, véhicules, personnes : ils bougent, la confirmation temporelle les écarte ;
- l'agent peut recaler la référence à la main (« montrer la piste propre »).
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .detector import Detection

UNKNOWN_LABEL = "Objet inconnu"


class ChangeDetector:
    def __init__(self, work_width: int = 320, calib_frames: int = 8, diff_threshold: int = 28,
                 min_area_frac: float = 0.0006, max_area_frac: float = 0.1, global_change_frac: float = 0.25,
                 learn_rate: float = 0.03, auto_recal_s: float = 3.0):
        self.work_width = work_width
        self.calib_frames = calib_frames
        self.diff_threshold = diff_threshold
        self.min_area_frac = min_area_frac
        self.max_area_frac = max_area_frac
        self.global_change_frac = global_change_frac
        self.learn_rate = learn_rate
        self.auto_recal_s = auto_recal_s
        self.reset()

    def reset(self) -> None:
        self.reference: np.ndarray | None = None
        self._calib: list[np.ndarray] = []
        self._global_since: float | None = None
        self.state = "calibrage"
        self.changed_frac = 0.0
        self.recalibrations = 0

    def _prep(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        scale = self.work_width / w
        small = cv2.resize(frame, (self.work_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32), scale

    def update(self, frame: np.ndarray, now: float | None = None) -> list[Detection]:
        """Retourne les zones nouvelles (en coordonnées de l'image d'origine)."""
        now = now or time.time()
        cur, scale = self._prep(frame)

        if self.reference is None or self.reference.shape != cur.shape:
            self._calib.append(cur)
            self.state = "calibrage"
            if len(self._calib) >= self.calib_frames:
                self.reference = np.median(np.stack(self._calib), axis=0).astype(np.float32)
                self._calib = []
                self.state = "actif"
            return []

        # Normalisation de luminosité : un nuage ou l'exposition auto du téléphone ne doivent pas tout « changer ».
        ref_mean, cur_mean = float(self.reference.mean()), float(cur.mean())
        if cur_mean > 1:
            cur = np.clip(cur * (ref_mean / cur_mean), 0, 255)

        diff = cv2.absdiff(cur, self.reference)
        mask = (diff > self.diff_threshold).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        self.changed_frac = float(np.count_nonzero(mask)) / mask.size

        # Changement global : caméra bougée, éblouissement… On ne signale rien et on recale si ça dure.
        if self.changed_frac > self.global_change_frac:
            self.state = "perturbe"
            if self._global_since is None:
                self._global_since = now
            elif now - self._global_since >= self.auto_recal_s:
                self.reset()
                self.recalibrations += 1
            return []
        self._global_since = None
        self.state = "actif"

        # Mise à jour lente de la référence, seulement là où rien n'a changé : un objet posé reste visible.
        background = mask == 0
        self.reference[background] = ((1 - self.learn_rate) * self.reference[background]
                                      + self.learn_rate * cur[background])

        area = mask.shape[0] * mask.shape[1]
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            frac = a / area
            if frac < self.min_area_frac or frac > self.max_area_frac:
                continue
            # Score = contraste moyen de la zone, ramené entre 0 et 1 (sert seulement à classer).
            score = float(min(1.0, diff[y:y + h, x:x + w][mask[y:y + h, x:x + w] > 0].mean() / 100))
            out.append(Detection(x / scale, y / scale, (x + w) / scale, (y + h) / scale, score, -1, UNKNOWN_LABEL))
        return out

    def info(self) -> dict:
        return {"etat": self.state, "zone_changee": round(self.changed_frac, 3), "recalages_auto": self.recalibrations}


def only_unknown(changes: list[Detection], known: list[Detection], margin: float = 0.15) -> list[Detection]:
    """Écarte les zones déjà expliquées par une détection YOLO (débris connu)."""
    out = []
    for c in changes:
        cx, cy = (c.x1 + c.x2) / 2, (c.y1 + c.y2) / 2
        explained = False
        for k in known:
            mx, my = (k.x2 - k.x1) * margin, (k.y2 - k.y1) * margin
            if k.x1 - mx <= cx <= k.x2 + mx and k.y1 - my <= cy <= k.y2 + my:
                explained = True
                break
        if not explained:
            out.append(c)
    return out
