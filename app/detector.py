"""Détecteur YOLOv8 exécuté avec ONNX Runtime (CPU).

Le modèle est entraîné avec Ultralytics puis exporté en ONNX : le serveur n'a
besoin ni de PyTorch ni de GPU, ce qui réduit le coût de la station au sol.
"""
from __future__ import annotations

import ast
import time
from dataclasses import dataclass, asdict

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int
    label: str

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("x1", "y1", "x2", "y2"):
            d[k] = round(d[k], 1)
        d["conf"] = round(d["conf"], 3)
        return d


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Redimensionne en gardant les proportions et complète en gris (comme Ultralytics)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = resized
    return out, r, (left, top)


class YoloOnnxDetector:
    def __init__(self, model_path: str, conf: float = 0.35, iou: float = 0.5, imgsz: int | None = None):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.imgsz = imgsz or (shape[2] if isinstance(shape[2], int) else 640)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names: dict[int, str] = ast.literal_eval(meta["names"]) if "names" in meta else {}
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self.last_latency_ms = 0.0

    def _infer(self, img: np.ndarray) -> list[Detection]:
        lb, r, (dx, dy) = letterbox(img, self.imgsz)
        blob = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: blob})[0][0]  # (4 + nc, N)
        out = out.T
        scores = out[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self.conf
        if not keep.any():
            return []
        out, cls, conf = out[keep], cls[keep], conf[keep]
        cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        x1 = (cx - w / 2 - dx) / r
        y1 = (cy - h / 2 - dy) / r
        x2 = (cx + w / 2 - dx) / r
        y2 = (cy + h / 2 - dy) / r
        H, W = img.shape[:2]
        x1, x2 = x1.clip(0, W), x2.clip(0, W)
        y1, y2 = y1.clip(0, H), y2.clip(0, H)
        return [
            Detection(float(a), float(b), float(c), float(d), float(s), int(k), self.names.get(int(k), str(int(k))))
            for a, b, c, d, s, k in zip(x1, y1, x2, y2, conf, cls)
        ]

    def detect(self, img: np.ndarray, tiles: int = 1, overlap: float = 0.2) -> list[Detection]:
        """Détecte sur l'image entière et, si tiles > 1, sur une grille de tuiles.

        Les débris sont petits dans une vue large de caméra : découper l'image
        en tuiles agrandit chaque objet avant l'inférence.
        """
        t0 = time.perf_counter()
        dets = self._infer(img)
        if tiles > 1:
            H, W = img.shape[:2]
            tw, th = W / tiles, H / tiles
            ox, oy = tw * overlap, th * overlap
            for i in range(tiles):
                for j in range(tiles):
                    x0, y0 = int(max(0, j * tw - ox)), int(max(0, i * th - oy))
                    x1, y1 = int(min(W, (j + 1) * tw + ox)), int(min(H, (i + 1) * th + oy))
                    for d in self._infer(img[y0:y1, x0:x1]):
                        d.x1 += x0; d.x2 += x0; d.y1 += y0; d.y2 += y0
                        dets.append(d)
        dets = self._nms(dets)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return dets

    def _nms(self, dets: list[Detection]) -> list[Detection]:
        if len(dets) < 2:
            return dets
        boxes = [[d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1] for d in dets]
        idx = cv2.dnn.NMSBoxes(boxes, [d.conf for d in dets], self.conf, self.iou)
        return [dets[i] for i in np.array(idx).flatten()]

    def info(self) -> dict:
        return {
            "model": self.model_path.replace("\\", "/").split("/")[-1],
            "imgsz": self.imgsz,
            "classes": len(self.names),
            "names": self.names,
            "conf": self.conf,
            "iou": self.iou,
            "runtime": f"onnxruntime {ort.__version__} (CPU)",
        }


def draw(img: np.ndarray, dets: list[Detection], confirmed_ids: set[int] | None = None) -> np.ndarray:
    out = img.copy()
    for d in dets:
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(out, p1, p2, (36, 155, 233), 2)
        text = f"{d.label} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (p1[0], p1[1] - th - 8), (p1[0] + tw + 6, p1[1]), (36, 155, 233), -1)
        cv2.putText(out, text, (p1[0] + 3, p1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    return out
