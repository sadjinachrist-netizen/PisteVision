"""Liste les webcams vues par Windows et enregistre une image de chacune, pour savoir quel numéro
mettre dans « Source » (par exemple l'iPhone via iVCam).

Usage : python tools/list_cameras.py      → images dans runtime/webcams/webcam_<n>.jpg
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.camera import open_source  # noqa: E402

out = Path(__file__).resolve().parent.parent / "runtime" / "webcams"
out.mkdir(parents=True, exist_ok=True)
import cv2  # noqa: E402

for i in range(5):
    cap = open_source(str(i))
    if not cap.isOpened():
        continue
    frame = None
    for _ in range(15):  # les premières images sont souvent noires
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    if frame is None:
        print(f"Source {i} : ouverte mais aucune image")
        continue
    p = out / f"webcam_{i}.jpg"
    cv2.imwrite(str(p), frame)
    lum = frame.mean()
    print(f"Source {i} : {frame.shape[1]}x{frame.shape[0]}, luminosite {lum:.0f}{' (image noire ?)' if lum < 15 else ''}, image : {p}")
