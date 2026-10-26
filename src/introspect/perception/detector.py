"""Frozen YOLOv8 wrapper. Signal-extraction hooks are added here in weeks 6-7."""
from pathlib import Path

import torch
from ultralytics import YOLO

from introspect.labels.failure import Detection

MODELS = Path(__file__).resolve().parents[3] / "models"
COCO_KIND = {0: "person", 1: "cyclist", 2: "vehicle", 3: "vehicle", 5: "vehicle", 7: "vehicle"}


class Detector:
    def __init__(self, weights: str = "yolov8n.pt", device: str | None = None, conf: float = 0.1, imgsz: int = 640):
        self.model = YOLO(str(MODELS / weights))
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.conf, self.imgsz = conf, imgsz

    def __call__(self, img_bgr) -> list[Detection]:
        r = self.model.predict(img_bgr, device=self.device, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        out = []
        for box, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            kind = COCO_KIND.get(int(c))
            if kind:
                out.append(Detection(box=tuple(box), kind=kind, conf=float(s)))
        return out
