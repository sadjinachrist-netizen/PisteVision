"""Multiplie les images de la file « à apprendre » par copier-coller des objets sur d'autres images de piste.

Entrée : le ZIP téléchargé depuis le tableau de bord (Alertes → File « à apprendre » → Télécharger).
Sortie : un jeu de données YOLO prêt à entraîner (images/ et labels/ en train et val, data.yaml).

Principe : chaque objet confirmé est découpé (contour estimé par GrabCut, bords adoucis), puis recollé
sur des images de piste sans objet (les faux positifs du ZIP et, si on en donne, un dossier de fonds),
à d'autres endroits, d'autres tailles, avec d'autres lumières. Une vraie image en donne des dizaines.

La validation (val) ne contient que des images réelles, d'alertes jamais vues pendant l'entraînement :
les copies synthétiques ne servent qu'à l'entraînement, sinon le score serait trompeur.

Usage :
    python tools/augmenter_copier_coller.py pistevision_a_apprendre_20261205.zip dataset_augmente
    python tools/augmenter_copier_coller.py export.zip sortie --copies 30 --fonds D:/images/piste_vide --val 0.2
"""
from __future__ import annotations

import argparse
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def read_zip(path: Path):
    """Retourne (classes, [(nom, image, [(classe, cx, cy, w, h), ...])])."""
    z = zipfile.ZipFile(path)
    names = set(z.namelist())
    classes = z.read("classes.txt").decode("utf-8").split("\n")
    classes = [c for c in classes if c.strip()]
    items = []
    for n in sorted(names):
        if not n.startswith("images/") or Path(n).suffix.lower() not in IMG_EXT:
            continue
        stem = Path(n).stem
        img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        lab = f"labels/{stem}.txt"
        boxes = []
        if lab in names:
            for line in z.read(lab).decode("utf-8").splitlines():
                p = line.split()
                if len(p) == 5:
                    boxes.append((int(p[0]), *map(float, p[1:])))
        items.append((stem, img, boxes))
    return classes, items


def alert_of(stem: str) -> str:
    """« PV-0012_03 » → « PV-0012 » : toutes les images d'une alerte restent du même côté (train ou val)."""
    return stem.split("_")[0]


def to_px(box, W, H):
    _, cx, cy, w, h = box
    return (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H


def cut_object(img, box_px, margin=0.25):
    """Découpe l'objet et son masque adouci (GrabCut dans le cadre, ellipse si GrabCut échoue)."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box_px
    bw, bh = x2 - x1, y2 - y1
    X1, Y1 = int(max(0, x1 - margin * bw)), int(max(0, y1 - margin * bh))
    X2, Y2 = int(min(W, x2 + margin * bw)), int(min(H, y2 + margin * bh))
    crop = img[Y1:Y2, X1:X2].copy()
    ch, cw = crop.shape[:2]
    if ch < 6 or cw < 6:
        return None
    rect = (int(x1 - X1), int(y1 - Y1), max(2, int(bw)), max(2, int(bh)))
    mask = np.zeros((ch, cw), np.uint8)
    ok = False
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(crop, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
        m = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
        frac = m[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]].mean() if rect[2] and rect[3] else 0
        ok = 0.1 <= frac <= 0.97
    except cv2.error:
        pass
    if not ok:  # contour inconnu : ellipse inscrite dans le cadre
        m = np.zeros((ch, cw), np.float32)
        cv2.ellipse(m, (rect[0] + rect[2] // 2, rect[1] + rect[3] // 2), (rect[2] // 2, rect[3] // 2), 0, 0, 360, 1.0, -1)
    k = max(3, (min(ch, cw) // 12) | 1)
    m = cv2.GaussianBlur(m, (k, k), 0)
    ys, xs = np.where(m > 0.05)
    if not len(xs):
        return None
    a, b, c, d = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return crop[a:b, c:d], m[a:b, c:d]


def jitter(obj, mask, rng: random.Random, scale: float):
    """Taille, retournement, rotation par quart de tour, lumière et contraste."""
    if rng.random() < 0.5:
        obj, mask = obj[:, ::-1], mask[:, ::-1]
    r = rng.choice([0, 0, 1, 2, 3])
    if r:
        obj, mask = np.rot90(obj, r), np.rot90(mask, r)
    h, w = obj.shape[:2]
    nw, nh = max(4, int(w * scale)), max(4, int(h * scale))
    obj = cv2.resize(np.ascontiguousarray(obj), (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    mask = cv2.resize(np.ascontiguousarray(mask), (nw, nh), interpolation=cv2.INTER_LINEAR)
    alpha, beta = rng.uniform(0.75, 1.25), rng.uniform(-20, 20)
    obj = cv2.convertScaleAbs(obj, alpha=alpha, beta=beta)
    return obj, mask


def overlaps(box, boxes, pad=4):
    x1, y1, x2, y2 = box
    return any(not (x2 + pad < a or b + pad < x1 or y2 + pad < c or d + pad < y1) for a, c, b, d in boxes)


def paste(bg, bg_boxes_px, obj, mask, rng: random.Random):
    H, W = bg.shape[:2]
    h, w = obj.shape[:2]
    if h >= H or w >= W:
        return None
    for _ in range(25):
        x, y = rng.randint(0, W - w), rng.randint(0, H - h)
        if not overlaps((x, y, x + w, y + h), bg_boxes_px):
            m = mask[..., None]
            roi = bg[y:y + h, x:x + w].astype(np.float32)
            bg[y:y + h, x:x + w] = (roi * (1 - m) + obj.astype(np.float32) * m).clip(0, 255).astype(np.uint8)
            ys, xs = np.where(mask > 0.5)
            if not len(xs):
                return None
            return x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1
    return None


def yolo_line(k, box_px, W, H):
    x1, y1, x2, y2 = box_px
    return f"{k} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path, help="ZIP de la file « à apprendre »")
    ap.add_argument("sortie", type=Path, help="dossier du jeu de données à créer")
    ap.add_argument("--copies", type=int, default=20, help="copies synthétiques par objet réel (20)")
    ap.add_argument("--fonds", type=Path, help="dossier d'images de piste vide en plus des faux positifs")
    ap.add_argument("--val", type=float, default=0.2, help="part des alertes gardées pour la validation (0,2)")
    ap.add_argument("--graine", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.graine)

    classes, items = read_zip(args.zip)
    alerts = sorted({alert_of(s) for s, _, _ in items})
    rng.shuffle(alerts)
    n_val = int(round(len(alerts) * args.val)) if len(alerts) > 1 else 0
    val_alerts = set(alerts[:n_val])

    for split in ("train", "val"):
        (args.sortie / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.sortie / "labels" / split).mkdir(parents=True, exist_ok=True)

    def save(split, stem, img, lines):
        cv2.imwrite(str(args.sortie / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (args.sortie / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    # 1. Images réelles, réparties par alerte
    counts = {"train": {}, "val": {}}
    for stem, img, boxes in items:
        split = "val" if alert_of(stem) in val_alerts else "train"
        H, W = img.shape[:2]
        save(split, stem, img, [yolo_line(b[0], to_px(b, W, H), W, H) for b in boxes])
        for b in boxes:
            counts[split][b[0]] = counts[split].get(b[0], 0) + 1

    # 2. Fonds : faux positifs de l'entraînement + dossier facultatif ; à défaut, les images réelles d'entraînement
    # Chaque fond porte ses objets déjà étiquetés [(classe, cadre en pixels)], recopiés dans l'image produite.
    fonds = [(img, []) for stem, img, boxes in items if not boxes and alert_of(stem) not in val_alerts]
    if args.fonds and args.fonds.is_dir():
        for f in sorted(args.fonds.iterdir()):
            if f.suffix.lower() in IMG_EXT and (im := cv2.imread(str(f))) is not None:
                fonds.append((im, []))
    if not fonds:
        fonds = [(img, [(b[0], to_px(b, img.shape[1], img.shape[0])) for b in boxes]) for stem, img, boxes in items
                 if alert_of(stem) not in val_alerts]
        print("Aucun fond vide (ni faux positif ni --fonds) : collage sur les images réelles, à côté des objets existants.")

    # 3. Objets réels de l'entraînement → copies synthétiques
    n_syn, synth = 0, {}
    for stem, img, boxes in items:
        if alert_of(stem) in val_alerts:
            continue
        H, W = img.shape[:2]
        for j, b in enumerate(boxes):
            cut = cut_object(img, to_px(b, W, H))
            if cut is None:
                continue
            obj, mask = cut
            for c in range(args.copies):
                bg, bg_boxes = rng.choice(fonds)
                canvas = bg.copy()
                scale = rng.uniform(0.6, 1.4) * canvas.shape[1] / W  # même ordre de taille qu'à l'origine
                o, m = jitter(obj, mask, rng, scale)
                box = paste(canvas, [bp for _, bp in bg_boxes], o, m, rng)
                if box is None:
                    continue
                Hc, Wc = canvas.shape[:2]
                lines = [yolo_line(bk, bp, Wc, Hc) for bk, bp in bg_boxes] + [yolo_line(b[0], box, Wc, Hc)]
                save("train", f"syn_{stem}_{j}_{c:03d}", canvas, lines)
                n_syn += 1
                synth[b[0]] = synth.get(b[0], 0) + 1

    (args.sortie / "data.yaml").write_text(
        f"path: {args.sortie.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        f"nc: {len(classes)}\nnames:\n" + "".join(f"  {i}: \"{n}\"\n" for i, n in enumerate(classes)), encoding="utf-8")

    print(f"Alertes : {len(alerts)} ({len(alerts) - n_val} entraînement, {n_val} validation)")
    print(f"Images réelles : {len(items)} · copies synthétiques : {n_syn}")
    print(f"{'Classe':<28}{'réel train':>11}{'synth.':>8}{'réel val':>10}")
    for k, name in enumerate(classes):
        r, s, v = counts["train"].get(k, 0), synth.get(k, 0), counts["val"].get(k, 0)
        if r or s or v:
            print(f"{name:<28}{r:>11}{s:>8}{v:>10}")
    print(f"\nJeu de données prêt : {args.sortie / 'data.yaml'}")


if __name__ == "__main__":
    main()
