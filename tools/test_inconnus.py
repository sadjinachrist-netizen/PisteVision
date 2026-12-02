"""Test de la brique 1 (objets inconnus) sur les cas qui piègent une comparaison d'images.

Fond de carrelage avec joints (comme dans l'essai iVCam du 2/12) : la moindre secousse de la
caméra décale les joints et peut faire croire à des dizaines d'objets nouveaux.

Scénarios : piste propre, caméra bougée puis reposée, caméra tenue à la main, objet posé,
variation de lumière. Usage : python tools/test_inconnus.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.unknown import ChangeDetector  # noqa: E402

rng = np.random.default_rng(0)
H, W = 540, 960
BIG = np.full((H + 200, W + 200), 190, np.uint8)
BIG = cv2.add(BIG, rng.integers(0, 25, BIG.shape, dtype=np.uint8))
for k in range(0, BIG.shape[1], 120):
    cv2.line(BIG, (k, 0), (k + 60, BIG.shape[0]), 120, 3)   # joints de carrelage
for k in range(0, BIG.shape[0], 120):
    cv2.line(BIG, (0, k), (BIG.shape[1], k + 30), 120, 3)
BIG = cv2.cvtColor(cv2.GaussianBlur(BIG, (3, 3), 0), cv2.COLOR_GRAY2BGR)


def view(dx: int = 0, dy: int = 0, obj: bool = False, gain: float = 1.0) -> np.ndarray:
    img = BIG[100 + dy:100 + dy + H, 100 + dx:100 + dx + W].copy()
    if obj:
        cv2.circle(img, (600 - dx, 300 - dy), 16, (60, 160, 200), 6)  # bague posée au sol
    img = cv2.convertScaleAbs(img, alpha=gain)
    return cv2.add(img, rng.integers(0, 5, img.shape, dtype=np.uint8))  # bruit du capteur


def run(det: ChangeDetector, frames: list[np.ndarray], t0: float, fps: float = 4) -> tuple[list[int], float]:
    counts = []
    for i, f in enumerate(frames):
        counts.append(len(det.update(f, t0 + i / fps)))
    return counts, t0 + len(frames) / fps


def check(cond: bool, msg: str) -> None:
    print(("OK   " if cond else "ÉCHEC") + " " + msg)
    if not cond:
        raise SystemExit(1)


det = ChangeDetector()
t = 1000.0
c, t = run(det, [view() for _ in range(12)], t)
check(det.state == "actif" and sum(c) == 0, "piste propre : référence prise, aucune zone signalée")

c, t = run(det, [view(dx=6, dy=4) for _ in range(20)], t)  # caméra bougée de quelques pixels puis immobile
check(sum(c) == 0, f"caméra bougée : aucune zone signalée (décalage mesuré {det.info()['decalage_px']} px)")
check(det.info()["recalages_auto"] >= 1 and det.state == "actif", "caméra bougée : référence recalée sur la nouvelle position")

jitter = [view(dx=int(rng.integers(-8, 9)), dy=int(rng.integers(-8, 9))) for _ in range(40)]
c, t = run(det, jitter, t)  # caméra tenue à la main pendant 10 s
check(sum(c) == 0, "caméra tenue à la main : aucune zone signalée")

c, t = run(det, [view(dx=6, dy=4) for _ in range(16)], t)  # reposée
check(det.state == "actif" and sum(c) == 0, "caméra reposée : surveillance active de nouveau")

c, t = run(det, [view(dx=6, dy=4, obj=True) for _ in range(12)], t)
check(c[-1] == 1, "objet posé : une zone signalée")

c, t = run(det, [view(dx=6, dy=4, obj=True, gain=1.15) for _ in range(8)], t)  # nuage / exposition auto
check(all(x <= 1 for x in c), "variation de lumière : pas de nouvelles zones")
print("\nTous les tests de la brique 1 sont passés.")
