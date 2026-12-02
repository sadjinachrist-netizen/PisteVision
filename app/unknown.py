"""Brique 1 : repérer ce qui est nouveau sur la piste, même si le modèle ne le connaît pas.

YOLO ne voit que les 31 classes qu'il a apprises : une bague ou une montre posée
sur la piste ne déclenche rien. Nos caméras étant fixes, on garde pour chacune
une image de référence de la piste propre et on compare chaque nouvelle image à
cette référence. Une zone qui a changé et reste immobile (confirmation
temporelle, comme pour YOLO) signale un « objet inconnu ».

Parades contre les fausses alertes :
- lumière qui varie : l'image est normalisée en luminosité avant comparaison et la
  référence se met à jour lentement, seulement là où rien n'a changé ;
- caméra déplacée ou tenue à la main : le décalage global de l'image par rapport à la
  référence est mesuré (corrélation de phase) ; au-delà de quelques pixels, ou si une
  grande partie de l'image change, ou si trop de zones changent à la fois, on ne
  signale rien et la référence est recalée dès que l'image redevient stable ;
- la référence n'est prise que sur des images stables (pas pendant que la caméra bouge) ;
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
                 learn_rate: float = 0.03, auto_recal_s: float = 2.0, max_shift_px: float = 0.8,
                 max_blobs: int = 4, calib_stable_diff: float = 6.0, calm_s: float = 2.0):
        self.work_width = work_width
        self.calib_frames = calib_frames
        self.diff_threshold = diff_threshold
        self.min_area_frac = min_area_frac
        self.max_area_frac = max_area_frac
        self.global_change_frac = global_change_frac
        self.learn_rate = learn_rate
        self.auto_recal_s = auto_recal_s
        self.max_shift_px = max_shift_px  # en pixels de l'image de travail (320 px de large)
        self.max_blobs = max_blobs
        self.calib_stable_diff = calib_stable_diff
        self.calm_s = calm_s  # après une secousse, silence le temps que l'image se stabilise
        self.recalibrations = 0
        self._window: np.ndarray | None = None
        self.reset()

    def reset(self) -> None:
        self.reference: np.ndarray | None = None
        self.ref_color: np.ndarray | None = None
        self._calib: list[np.ndarray] = []
        self._global_since: float | None = None
        self.state = "calibrage"
        self.changed_frac = 0.0
        self.shift_px = 0.0
        self._calm_until = 0.0

    def _prep(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Image de travail en couleur (une bague dorée sur béton clair a presque la même luminosité
        que le sol : seule la couleur la distingue) et sa version en niveaux de gris."""
        h, w = frame.shape[:2]
        scale = self.work_width / w
        small = cv2.resize(frame, (self.work_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        color = cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)
        return color, cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), scale

    def update(self, frame: np.ndarray, now: float | None = None) -> list[Detection]:
        """Retourne les zones nouvelles (en coordonnées de l'image d'origine)."""
        now = now or time.time()
        cur_color, cur, scale = self._prep(frame)

        if self.reference is None or self.reference.shape != cur.shape:
            # Référence prise seulement sur une image stable : si la caméra bouge encore, on recommence.
            if self._calib and float(cv2.absdiff(cur, self._calib[-1][1]).mean()) > self.calib_stable_diff:
                self._calib = []
            self._calib.append((cur_color, cur))
            self.state = "calibrage"
            if len(self._calib) >= self.calib_frames:
                self.ref_color = np.median(np.stack([c for c, _ in self._calib]), axis=0).astype(np.float32)
                self.reference = cv2.cvtColor(self.ref_color, cv2.COLOR_BGR2GRAY)
                self._calib = []
                self.state = "actif"
            return []

        # Normalisation de luminosité : un nuage ou l'exposition auto du téléphone ne doivent pas tout « changer ».
        ref_mean, cur_mean = float(self.reference.mean()), float(cur.mean())
        if cur_mean > 1:
            k = ref_mean / cur_mean
            cur = np.clip(cur * k, 0, 255)
            cur_color = np.clip(cur_color * k, 0, 255)

        # Caméra bougée ? Décalage global de l'image par rapport à la référence (un petit objet ne le modifie pas).
        if self._window is None or self._window.shape != cur.shape:
            self._window = cv2.createHanningWindow((cur.shape[1], cur.shape[0]), cv2.CV_32F)
        # Copies : selon la version d'OpenCV, la fenêtre est appliquée en place et abîmerait la référence.
        (dx, dy), response = cv2.phaseCorrelate(self.reference.copy(), cur.copy(), self._window)
        # Sol sans texture : la mesure du décalage n'est pas fiable, on s'en remet à la part d'image changée.
        self.shift_px = float((dx * dx + dy * dy) ** 0.5) if response >= 0.05 else 0.0

        diff = cv2.absdiff(cur_color, self.ref_color).max(axis=2)  # écart sur la couleur la plus changée
        mask = (diff > self.diff_threshold).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        self.changed_frac = float(np.count_nonzero(mask)) / mask.size

        area = mask.shape[0] * mask.shape[1]
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs = [stats[i] for i in range(1, n) if self.min_area_frac <= stats[i][4] / area <= self.max_area_frac]

        # Perturbation globale (caméra bougée, éblouissement, trop de zones à la fois) : on ne signale rien
        # et on reprend la référence dès que ça dure (la nouvelle position de la caméra devient la référence).
        if self.shift_px > self.max_shift_px or self.changed_frac > self.global_change_frac or len(blobs) > self.max_blobs:
            self.state = "perturbe"
            self._calm_until = now + self.calm_s
            if self._global_since is None:
                self._global_since = now
            elif now - self._global_since >= self.auto_recal_s:
                self.reset()
                self.recalibrations += 1
            return []
        self._global_since = None
        if now < self._calm_until:
            self.state = "perturbe"
            return []
        self.state = "actif"

        # Mise à jour lente de la référence, seulement là où rien n'a changé : un objet posé reste visible.
        background = mask == 0
        self.ref_color[background] = ((1 - self.learn_rate) * self.ref_color[background]
                                      + self.learn_rate * cur_color[background])
        self.reference = cv2.cvtColor(self.ref_color, cv2.COLOR_BGR2GRAY)

        out = []
        for x, y, w, h, a in blobs:
            # Score = contraste moyen de la zone, ramené entre 0 et 1 (sert seulement à classer).
            score = float(min(1.0, diff[y:y + h, x:x + w][mask[y:y + h, x:x + w] > 0].mean() / 100))
            out.append(Detection(x / scale, y / scale, (x + w) / scale, (y + h) / scale, score, -1, UNKNOWN_LABEL))
        return out

    def info(self) -> dict:
        return {"etat": self.state, "zone_changee": round(self.changed_frac, 3), "decalage_px": round(self.shift_px, 1),
                "recalages_auto": self.recalibrations}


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
