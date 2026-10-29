"""Fabrique une vidéo de test à partir d'images du jeu de test (jamais vues à l'entraînement).

Sert à tester la chaîne temps réel sans caméra : la vidéo alterne des passages
« piste vide » et des passages où un débris est présent plusieurs secondes.
On la branche ensuite comme un capteur de type « fichier (test) ».

Usage : python tools/make_test_video.py --data datasets/fod_yolo --out runtime/test_piste.mp4
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("datasets/fod_yolo"))
    ap.add_argument("--out", type=Path, default=Path("runtime/test_piste.mp4"))
    ap.add_argument("--clips", type=int, default=6)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    random.seed(args.seed)

    seqs = defaultdict(list)
    with open(args.data / "metadata.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                seqs[r["sequence"]].append(r)
    chosen = random.sample([s for s in seqs.values() if len(s) >= 40], args.clips)

    W, H = 960, 540
    args.out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))

    def fit(img):
        img = cv2.resize(img, (H, H))
        canvas = cv2.resize(cv2.blur(img, (51, 51)), (W, H))  # fond flouté pour garder le 16:9
        x0 = (W - H) // 2
        canvas[:, x0:x0 + H] = img
        return canvas

    for seq in chosen:
        frames = sorted(seq, key=lambda r: r["image"])
        first = cv2.imread(str(args.data / "images" / "test" / frames[0]["image"]))
        empty = fit(cv2.blur(first, (61, 61)))  # « piste vide » : même fond, objet effacé par flou
        for _ in range(args.fps * 2):
            vw.write(empty)
        for r in frames[: args.fps * 5]:  # 5 s avec le débris
            vw.write(fit(cv2.imread(str(args.data / "images" / "test" / r["image"]))))
        print(f"séquence {frames[0]['sequence']} : {frames[0]['classe']} · {frames[0]['lumiere']}")
    vw.release()
    print("écrit :", args.out)


if __name__ == "__main__":
    main()
