"""Convertit FOD-A (Pascal VOC) au format YOLO avec un découpage sans fuite.

Pourquoi ne pas reprendre le découpage officiel (trainval.txt / test.txt) ?
FOD-A est extrait de vidéos : deux images consécutives sont presque identiques.
Le découpage officiel est aléatoire image par image, donc ~76 % des images de
test ont leur image voisine dans l'entraînement. Le modèle serait évalué sur
des images qu'il a quasiment déjà vues, et la mAP serait surestimée.

Ici on reconstitue les séquences vidéo (identifiants consécutifs, même classe,
mêmes conditions météo/lumière) puis, dans chaque séquence, on prend des blocs
contigus : 70 % entraînement, 15 % validation, 15 % test, en supprimant
quelques images tampon entre les blocs.

Usage :
    python data/prepare_fod.py --voc <dossier VOC2007> --out datasets/fod_yolo
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

WEATHER = ["Dry", "Wet"]
LIGHT = ["Bright", "Dim", "Dark"]


def read_annotations(voc: Path) -> list[dict]:
    rows = []
    for f in sorted((voc / "Annotations").glob("*.xml")):
        root = ET.parse(f).getroot()
        size = root.find("size")
        w, h = int(size.find("width").text), int(size.find("height").text)
        objs = []
        for o in root.findall("object"):
            b = o.find("bndbox")
            objs.append((o.find("name").text.strip(), *[float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]))
        rows.append({"id": f.stem, "w": w, "h": h, "objects": objs})
    return rows


def read_conditions(voc: Path) -> dict[str, tuple[str, str]]:
    path = voc / "ImageSets" / "Main" / "CategorizationData" / "FOD_categorization_annotations.csv"
    cond = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            cond[Path(r["File"]).stem] = (WEATHER[int(r["Weather"])], LIGHT[int(r["Light"])])
    return cond


def build_sequences(rows: list[dict], cond: dict) -> list[list[dict]]:
    """Regroupe les images consécutives d'une même vidéo."""
    seqs: list[list[dict]] = []
    prev_key, prev_id = None, None
    for r in rows:
        main_cls = r["objects"][0][0] if r["objects"] else None
        key = (main_cls, cond.get(r["id"]))
        i = int(r["id"])
        if seqs and key == prev_key and i == prev_id + 1:
            seqs[-1].append(r)
        else:
            seqs.append([r])
        prev_key, prev_id = key, i
    return seqs


def split_sequence(seq: list[dict], ratios=(0.7, 0.15, 0.15), gap: int = 8) -> dict[str, list[dict]]:
    n = len(seq)
    a = int(n * ratios[0])
    b = int(n * (ratios[0] + ratios[1]))
    return {
        "train": seq[: max(0, a - gap // 2)],
        "val": seq[a + gap // 2: max(a + gap // 2, b - gap // 2)],
        "test": seq[b + gap // 2:],
    }


def place(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)  # lien physique : instantané, pas de copie sur disque
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", required=True, type=Path, help="dossier VOC2007 (Annotations, JPEGImages, ImageSets)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gap", type=int, default=8, help="images tampon supprimées entre deux blocs")
    args = ap.parse_args()

    rows = read_annotations(args.voc)
    cond = read_conditions(args.voc)
    seqs = build_sequences(rows, cond)
    names = sorted({o[0] for r in rows for o in r["objects"]})
    cls_id = {n: i for i, n in enumerate(names)}
    print(f"{len(rows)} images, {len(seqs)} séquences vidéo, {len(names)} classes")

    out = args.out.resolve()
    meta_rows = []
    counts = defaultdict(Counter)
    for s_idx, seq in enumerate(seqs):
        for split, items in split_sequence(seq, gap=args.gap).items():
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            for r in items:
                place(args.voc / "JPEGImages" / f"{r['id']}.jpg", out / "images" / split / f"{r['id']}.jpg")
                lines = []
                for name, x1, y1, x2, y2 in r["objects"]:
                    cx, cy = (x1 + x2) / 2 / r["w"], (y1 + y2) / 2 / r["h"]
                    bw, bh = (x2 - x1) / r["w"], (y2 - y1) / r["h"]
                    lines.append(f"{cls_id[name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    counts[split][name] += 1
                (out / "labels" / split / f"{r['id']}.txt").write_text("\n".join(lines) + "\n")
                weather, light = cond.get(r["id"], ("?", "?"))
                area = max(((o[3] - o[1]) * (o[4] - o[2]) / (r["w"] * r["h"]) for o in r["objects"]), default=0)
                meta_rows.append({
                    "image": f"{r['id']}.jpg", "split": split, "sequence": s_idx,
                    "classe": r["objects"][0][0] if r["objects"] else "", "n_objets": len(r["objects"]),
                    "aire_relative": round(area, 5), "meteo": weather, "lumiere": light,
                })

    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_rows[0]))
        w.writeheader()
        w.writerows(meta_rows)

    # Listes d'images de test par condition, pour mesurer la nuit, la pluie et les petits objets.
    lists = out / "lists"
    lists.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for m in meta_rows:
        if m["split"] != "test":
            continue
        p = str(out / "images" / "test" / m["image"])
        groups[f"lumiere_{m['lumiere']}"].append(p)
        groups[f"meteo_{m['meteo']}"].append(p)
        groups["taille_petit" if m["aire_relative"] < 0.01 else "taille_normal"].append(p)
    for g, paths in groups.items():
        (lists / f"test_{g}.txt").write_text("\n".join(paths) + "\n")

    yaml = [f"path: {out.as_posix()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")

    summary = {s: {"images": sum(1 for m in meta_rows if m["split"] == s), "objets": sum(c.values())} for s, c in counts.items()}
    summary["sequences"] = len(seqs)
    summary["sous_ensembles_test"] = {g: len(p) for g, p in groups.items()}
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
