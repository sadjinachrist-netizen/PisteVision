"""Assemble le dossier à envoyer sur Hugging Face Spaces (SDK Docker).

Le Space ne contient que ce qui sert à faire tourner la station : l'application,
le modèle ONNX, une vidéo de démonstration, le Dockerfile et la fiche du Space.

Usage : python tools/preparer_hf_space.py   ->  dist/hf-space/
Ensuite : sur huggingface.co, Space > Files > « Add file » > « Upload files »,
glisser le CONTENU de dist/hf-space (pas le dossier lui-même), puis « Commit ».
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "hf-space"


def main() -> None:
    model = ROOT / "models" / "pistevision_yolov8n.onnx"
    video = ROOT / "runtime" / "test_piste.mp4"
    if not model.exists():
        raise SystemExit(f"Modèle introuvable : {model}")
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "models").mkdir(parents=True)
    shutil.copytree(ROOT / "app", OUT / "app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(model, OUT / "models" / model.name)
    shutil.copy2(ROOT / "requirements.txt", OUT / "requirements.txt")
    for f in ("Dockerfile", "README.md"):
        shutil.copy2(ROOT / "deploy" / "huggingface" / f, OUT / f)
    if video.exists():
        (OUT / "demo").mkdir()
        shutil.copy2(video, OUT / "demo" / video.name)
    else:
        print("Attention : runtime/test_piste.mp4 absent (python tools/make_test_video.py) : pas de caméra de démo.")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"Prêt : {OUT}  ({size:.1f} Mo)")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print("  ", p.relative_to(OUT).as_posix())


if __name__ == "__main__":
    main()
