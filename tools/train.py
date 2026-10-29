"""Entraîne YOLOv8n sur FOD-A avec les paramètres documentés dans le notebook (section 6).

Usage : python tools/train.py --epochs 30
"""
import argparse
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="reprendre après une coupure (runs/yolov8n_fod/weights/last.pt)")
    args = ap.parse_args()

    t0 = time.time()
    last = ROOT / "runs" / "yolov8n_fod" / "weights" / "last.pt"
    if args.resume and last.exists():
        YOLO(str(last)).train(resume=True)
        print(f"Entraînement terminé en {(time.time() - t0) / 60:.1f} min")
        raise SystemExit
    model = YOLO("yolov8n.pt")
    model.train(data=str(ROOT / "datasets" / "fod_yolo" / "data.yaml"), epochs=args.epochs, imgsz=320, batch=args.batch,
                device=0 if torch.cuda.is_available() else "cpu", seed=42, flipud=0.5, degrees=15, patience=10, cos_lr=True,
                project=str(ROOT / "runs"), name="yolov8n_fod", exist_ok=True, workers=args.workers, plots=True)
    print(f"Entraînement terminé en {(time.time() - t0) / 60:.1f} min")
