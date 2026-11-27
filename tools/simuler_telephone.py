"""Simule un téléphone qui envoie ses images à un capteur « Téléphone » (sans caméra réelle).

Envoie d'abord la piste propre (calibrage), puis pose un objet sur la piste : utile pour
répéter la démo ou vérifier une instance en ligne.

Usage :
  python tools/simuler_telephone.py --url http://localhost:8000 --camera 9 --user admin --password ...
  (--video chemin.mp4 pour envoyer une vraie vidéo à la place de l'image de synthèse)
"""
from __future__ import annotations

import argparse
import time

import cv2
import httpx
import numpy as np


def synthetic(with_object: bool, rng) -> np.ndarray:
    base = cv2.GaussianBlur(rng.normal(105, 18, (480, 640)).clip(0, 255).astype(np.uint8), (3, 3), 0)
    img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    if with_object:  # une montre : bracelet sombre et cadran clair
        cv2.rectangle(img, (395, 255), (445, 345), (40, 40, 45), -1)
        cv2.circle(img, (420, 300), 24, (210, 210, 200), -1)
        cv2.circle(img, (420, 300), 24, (90, 90, 95), 3)
    return img


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--camera", type=int, required=True)
    p.add_argument("--user", default="admin")
    p.add_argument("--password", required=True)
    p.add_argument("--video")
    p.add_argument("--fps", type=float, default=4)
    p.add_argument("--clean-s", type=float, default=4, help="secondes de piste propre avant l'objet")
    p.add_argument("--object-s", type=float, default=8, help="secondes avec l'objet posé")
    a = p.parse_args()

    c = httpx.Client(base_url=a.url, timeout=20)
    r = c.post("/api/login", json={"username": a.user, "password": a.password})
    r.raise_for_status()
    print("Connecté :", r.json()["full_name"])
    rng = np.random.default_rng(1)
    cap = cv2.VideoCapture(a.video) if a.video else None
    t_start = time.time()
    while time.time() - t_start < a.clean_s + a.object_s:
        t0 = time.time()
        if cap:
            ok, img = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
        else:
            img = synthetic(time.time() - t_start >= a.clean_s, rng)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        r = c.post(f"/api/cameras/{a.camera}/frame", content=buf.tobytes(), headers={"Content-Type": "image/jpeg"})
        r.raise_for_status()
        d = r.json()
        etat = (d["comparaison"] or {}).get("etat", "—")
        print(f"\r{time.time() - t_start:5.1f} s · comparaison : {etat:<10} · en observation : "
              f"{d['objets_en_observation']} connu(s), {d['inconnus_en_observation']} inconnu(s) · alertes ouvertes : "
              f"{d['alertes_ouvertes']}   ", end="", flush=True)
        time.sleep(max(0, 1 / a.fps - (time.time() - t0)))
    print()


if __name__ == "__main__":
    main()
