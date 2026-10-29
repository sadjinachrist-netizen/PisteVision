"""Confirmation temporelle des détections.

Une seule image ne suffit pas à lever une alerte : un reflet, un oiseau ou un
véhicule peuvent produire une détection isolée. Un débris, lui, reste immobile.
On suit donc chaque détection d'une image à l'autre et on ne confirme qu'un
objet visible et immobile pendant `confirm_s` secondes.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .detector import Detection


def iou(a: tuple, b: tuple) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    box: tuple
    label: str
    first_seen: float
    last_seen: float
    first_center: tuple
    hits: int = 1
    best_conf: float = 0.0
    label_votes: dict = field(default_factory=dict)
    alerted: bool = False
    alert_id: str | None = None

    @property
    def center(self) -> tuple:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


class TemporalConfirmer:
    def __init__(self, confirm_s: float = 2.0, forget_s: float = 3.0, min_hit_ratio: float = 0.5,
                 max_move_frac: float = 0.05, max_area_frac: float = 0.25, proc_fps: float = 4.0):
        self.confirm_s = confirm_s
        self.forget_s = forget_s
        self.min_hit_ratio = min_hit_ratio
        self.max_move_frac = max_move_frac  # déplacement max (fraction de la diagonale) pour rester « immobile »
        self.max_area_frac = max_area_frac  # au-delà : avion, véhicule, personne proche → ignoré
        self.proc_fps = proc_fps
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)

    def update(self, dets: list[Detection], now: float, frame_w: int, frame_h: int) -> tuple[list[Track], list[Track]]:
        """Retourne (pistes actives, pistes nouvellement confirmées)."""
        diag = (frame_w ** 2 + frame_h ** 2) ** 0.5
        frame_area = frame_w * frame_h
        dets = [d for d in dets if (d.x2 - d.x1) * (d.y2 - d.y1) / frame_area <= self.max_area_frac]

        unmatched = set(range(len(dets)))
        for t in sorted(self.tracks, key=lambda t: -t.hits):
            best, best_iou = None, 0.3
            for i in unmatched:
                v = iou(t.box, dets[i].box)
                if v > best_iou:
                    best, best_iou = i, v
            if best is not None:
                d = dets[best]
                unmatched.discard(best)
                t.box = tuple(0.6 * a + 0.4 * b for a, b in zip(t.box, d.box))
                t.last_seen = now
                t.hits += 1
                t.best_conf = max(t.best_conf, d.conf)
                t.label_votes[d.label] = t.label_votes.get(d.label, 0) + d.conf
                t.label = max(t.label_votes, key=t.label_votes.get)

        for i in unmatched:
            d = dets[i]
            c = ((d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2)
            self.tracks.append(Track(next(self._ids), d.box, d.label, now, now, c, best_conf=d.conf,
                                     label_votes={d.label: d.conf}))

        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.forget_s]

        confirmed = []
        for t in self.tracks:
            if t.alerted:
                continue
            age = t.last_seen - t.first_seen
            expected = max(1.0, age * self.proc_fps)
            moved = ((t.center[0] - t.first_center[0]) ** 2 + (t.center[1] - t.first_center[1]) ** 2) ** 0.5 / diag
            if age >= self.confirm_s and t.hits / expected >= self.min_hit_ratio and moved <= self.max_move_frac:
                t.alerted = True
                confirmed.append(t)
        return self.tracks, confirmed
