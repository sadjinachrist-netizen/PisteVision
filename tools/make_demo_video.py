"""Fabrique une vidéo de démonstration « caméra fixe » à partir de photos du jeu de test.

Chaque scène montre la piste propre, puis un débris posé et immobile : de quoi montrer les fonctions de
l'application (alerte, son, page Agent). C'est un montage de photos, pas une mesure de performance : les
résultats du modèle se lisent dans le notebook, sur les 4 658 images de test. Les scènes sont choisies
pour être lisibles à l'écran (une rondelle presque invisible et une tôle trop grande pour être effacée
proprement de la photo ont été écartées) : ne pas en tirer un taux de réussite.

Usage : python tools/make_demo_video.py   (écrit runtime/demo_application.mp4)
"""
import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 960, 540, 10


def effacer(img, boites):
    """Piste propre : chaque débris est recouvert par le sol voisin, fondu dans la lumière de la photo."""
    h, w = img.shape[:2]
    out = img.copy()
    for x1, y1, x2, y2 in boites:
        x1, y1, x2, y2 = max(2, x1), max(2, y1), min(w - 3, x2), min(h - 3, y2)
        pas = x2 - x1 + 6
        x0 = x1 + pas if x2 + pas < w else x1 - pas  # sol pris à droite, sinon à gauche
        x0 = max(0, min(x0, w - (x2 - x1)))
        sol = out[y1:y2, x0:x0 + x2 - x1]
        masque = np.full(sol.shape[:2], 255, np.uint8)
        out = cv2.seamlessClone(sol, out, masque, ((x1 + x2) // 2, (y1 + y2) // 2), cv2.NORMAL_CLONE)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("datasets/fod_yolo"))
    ap.add_argument("--out", type=Path, default=Path("runtime/demo_application.mp4"))
    ap.add_argument("--classes", nargs="+", default=["Bolt", "Wrench", "Nut", "Pliers"])
    ap.add_argument("--vide", type=float, default=5, help="secondes de piste propre avant chaque débris")
    ap.add_argument("--debris", type=float, default=8, help="secondes avec le débris")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    with open(args.data / "metadata.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for k, classe in enumerate(args.classes):
        choix = [r for r in rows if r["classe"] == classe]
        if not choix:
            print("classe absente du test :", classe)
            continue
        r = random.choice(choix)
        img = cv2.imread(str(args.data / "images" / "test" / r["image"]))
        h, w = img.shape[:2]
        label = args.data / "labels" / "test" / (Path(r["image"]).stem + ".txt")
        boites = []
        for ligne in label.read_text().splitlines():
            _, cx, cy, bw, bh = map(float, ligne.split()[:5])
            m = 5
            boites.append((int((cx - bw / 2) * w) - m, int((cy - bh / 2) * h) - m,
                           int((cx + bw / 2) * w) + m, int((cy + bh / 2) * h) + m))
        propre = effacer(img, boites)
        x0 = [0, W - H, (W - H) // 2][k % 3]  # la photo change de place d'une scène à l'autre
        fond = cv2.resize(cv2.blur(propre, (51, 51)), (W, H))
        for photo, duree in ((propre, args.vide), (img, args.debris)):
            scene = fond.copy()
            scene[:, x0:x0 + H] = cv2.resize(photo, (H, H), interpolation=cv2.INTER_CUBIC)
            for _ in range(int(duree * FPS)):  # léger bruit de capteur
                vw.write(np.clip(scene + rng.normal(0, 2, scene.shape), 0, 255).astype(np.uint8))
        print(f"{k * (args.vide + args.debris) + args.vide:5.0f} s : {classe} ({r['image']}, {r['lumiere']})")
    vw.release()
    print("écrit :", args.out)


if __name__ == "__main__":
    main()
