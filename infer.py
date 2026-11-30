"""Inference script for the submission: RGB images in, detections out.

Each detection: class label (Fire / Smoke / Person), bbox (x_min, y_min, x_max, y_max) in
original-image pixels, confidence score.

CLI:
  python infer.py --model model_int8.onnx --source path/to/image_or_dir --out detections.json
  python infer.py --model model_int8.onnx --source img.jpg --tta          # flip TTA (+WBF)

Python:
  from infer import load_model
  det = load_model("model_int8.onnx")
  detections = det(rgb_uint8_array)   # list of {"label", "bbox", "score"}

Dependencies: numpy, opencv-python-headless, onnxruntime (+ ensemble-boxes for --tta).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wfd.detector import Detector  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model(path="model_int8.onnx", **kw) -> Detector:
    return Detector(path, **kw)


def read_rgb(path: str):
    im = cv2.imread(path, cv2.IMREAD_COLOR)  # applies EXIF orientation
    if im is None:
        raise ValueError(f"cannot read {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_int8.onnx")
    ap.add_argument("--source", required=True, help="image file or directory")
    ap.add_argument("--out", default="detections.json")
    ap.add_argument("--imgsz", type=int, default=None, help="default: size stored in the model")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--tta-scales", default="1.0")
    a = ap.parse_args()

    det = load_model(a.model, imgsz=a.imgsz, conf=a.conf, iou=a.iou, max_det=a.max_det, tta=a.tta,
                     tta_scales=tuple(float(s) for s in a.tta_scales.split(",")))
    src = Path(a.source)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS) if src.is_dir() else [src]
    results = []
    for p in files:
        results.append({"image": str(p), "detections": det(read_rgb(str(p)))})
    Path(a.out).write_text(json.dumps(results, indent=1))
    n = sum(len(r["detections"]) for r in results)
    print(f"{len(files)} images, {n} detections -> {a.out} (model {det.size_bytes} bytes)")


if __name__ == "__main__":
    main()
