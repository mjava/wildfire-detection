"""COCO-style mAP@0.50:0.95 (pycocotools) of an exported ONNX model on a YOLO-format split.

Usage:
  python -m tools.evaluate --model model_int8.onnx --images data/wfd/images/val [--tta] [--imgsz 960]
Labels are read from the sibling 'labels' directory (Ultralytics layout).
"""
from __future__ import annotations

import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from wfd.detector import Detector

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def build_gt(paths: list[Path], names: list[str]):
    images, anns = [], []
    for img_id, p in enumerate(paths, 1):
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        images.append({"id": img_id, "file_name": p.name, "width": w, "height": h})
        lp = label_path(p)
        if lp.exists():
            for line in lp.read_text().split("\n"):
                v = line.split()
                if len(v) < 5:
                    continue
                c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:5])
                x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                bw, bh = bw * w, bh * h
                anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": c + 1,
                             "bbox": [x1, y1, bw, bh], "area": bw * bh, "iscrowd": 0})
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(names)]
    return {"images": images, "annotations": anns, "categories": cats}


def evaluate(model, images_dir, imgsz=None, tta=False, tta_scales=(1.0,), max_images=None,
             conf=0.001, iou=0.7, max_det=300, workers=1, out_json=None):
    det = Detector(model, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, tta=tta, tta_scales=tta_scales)
    paths = sorted(p for p in Path(images_dir).rglob("*") if p.suffix.lower() in IMG_EXTS)
    if max_images:
        paths = paths[:: max(1, len(paths) // max_images)][:max_images]
    gt = build_gt(paths, det.names)
    t0 = time.time()

    def run(args):
        img_id, p = args
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        b, s, c = det.predict(im)
        return [{"image_id": img_id, "category_id": int(ci) + 1,
                 "bbox": [float(bi[0]), float(bi[1]), float(bi[2] - bi[0]), float(bi[3] - bi[1])],
                 "score": float(si)} for bi, si, ci in zip(b, s, c)]

    dets = []
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(run, enumerate(paths, 1)):
            dets.extend(r)
    dt = time.time() - t0

    with redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = gt
        cg.createIndex()
        cd = cg.loadRes(dets) if dets else None
    res = {"model": str(model), "model_bytes": det.size_bytes, "imgsz": det.imgsz, "tta": tta,
           "n_images": len(paths), "sec_per_image": round(dt / max(1, len(paths)), 4)}
    if cd is None:
        res.update({"mAP50_95": 0.0, "mAP50": 0.0})
    else:
        E = COCOeval(cg, cd, "bbox")
        # official COCO protocol: AP is computed over the top-100 detections per image
        with redirect_stdout(io.StringIO()):
            E.evaluate()
            E.accumulate()
        buf = io.StringIO()
        with redirect_stdout(buf):
            E.summarize()
        res["mAP50_95"], res["mAP50"] = round(float(E.stats[0]), 4), round(float(E.stats[1]), 4)
        res["APsmall_medium_large"] = [round(float(x), 4) for x in E.stats[3:6]]
        prec = E.eval["precision"]  # [T, R, K, A, M]
        per = {}
        for k, cat in enumerate(E.params.catIds):
            p = prec[:, :, k, 0, -1]
            per[det.names[cat - 1]] = round(float(p[p > -1].mean()), 4) if (p > -1).any() else None
        res["AP50_95_per_class"] = per
    n_gt = {}
    for a in gt["annotations"]:
        n = det.names[a["category_id"] - 1]
        n_gt[n] = n_gt.get(n, 0) + 1
    res["gt_boxes_per_class"] = n_gt
    print(json.dumps(res, indent=2))
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True, help="e.g. data/wfd/images/val")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--tta-scales", default="1.0", help="comma list, e.g. 0.83,1.0,1.17")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()
    evaluate(a.model, a.images, a.imgsz, a.tta, tuple(float(s) for s in a.tta_scales.split(",")),
             a.max_images, a.conf, a.iou, workers=a.workers, out_json=a.out_json)


if __name__ == "__main__":
    main()
