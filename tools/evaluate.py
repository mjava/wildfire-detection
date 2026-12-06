"""Score a model exactly as the server does: predict.py + pycocotools mAP@0.50:0.95, top 100 per image.

  python -m tools.evaluate --model model.onnx --images data/org/images/val
Labels are read from the sibling 'labels' directory (Ultralytics layout); only class ids 0-2
(Fire, Smoke, Ground vehicle) are scored, like on the server. Also reports per-image latency with
2 threads, the server's setting (it times out above ~1 s/image).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import cv2
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import predict as P

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_M = None


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def build_gt(paths: list[Path]):
    images, anns = [], []
    for img_id, p in enumerate(paths, 1):
        h, w = cv2.imread(str(p)).shape[:2]
        images.append({"id": img_id, "file_name": p.name, "width": w, "height": h})
        lp = label_path(p)
        for line in (lp.read_text().splitlines() if lp.exists() else []):
            v = line.split()
            if len(v) < 5 or int(float(v[0])) not in (0, 1, 2):
                continue
            c, cx, cy, bw, bh = int(float(v[0])), *map(float, v[1:5])
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": c + 1,
                         "bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h],
                         "area": bw * w * bh * h, "iscrowd": 0})
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(P.LABELS)]
    return {"images": images, "annotations": anns, "categories": cats}


def _init(model_path, imgsz, iou=None, tta=None):
    global _M
    if tta is not None:
        os.environ["WFD_TTA"] = tta
    if imgsz:
        os.environ["WFD_IMGSZ"] = str(imgsz)
    if iou:
        os.environ["WFD_IOU"] = str(iou)
    _M = P.load_model(model_path)


def _run(args):
    img_id, p = args
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    t = time.perf_counter()
    dets = P.predict(_M, im)
    dt = time.perf_counter() - t
    cid = {n: i + 1 for i, n in enumerate(P.LABELS)}
    return dt, [{"image_id": img_id, "category_id": cid[d["label"]],
                 "bbox": [d["box"][0], d["box"][1], d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]],
                 "score": d["score"]} for d in dets]


def evaluate(model, images_dir, imgsz=None, max_images=None, procs=4, out_json=None, iou=None, tta=None):
    paths = sorted(p for p in Path(images_dir).rglob("*") if p.suffix.lower() in IMG_EXTS)
    if max_images:
        paths = paths[:: max(1, len(paths) // max_images)][:max_images]
    gt = build_gt(paths)
    dets, times = [], []
    with ProcessPoolExecutor(procs, initializer=_init, initargs=(model, imgsz, iou, tta)) as ex:
        for dt, d in ex.map(_run, enumerate(paths, 1), chunksize=8):
            times.append(dt)
            dets.extend(d)
    times.sort()
    with redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = gt
        cg.createIndex()
    res = {"model": str(model), "model_bytes": os.path.getsize(model), "imgsz": imgsz or "from model", "nms_iou": iou or "from model",
           "tta": "from model" if tta is None else (tta or "none"),
           "n_images": len(paths), "median_ms_2threads": round(1000 * times[len(times) // 2], 1) if times else None,
           "p95_ms_2threads": round(1000 * times[int(len(times) * 0.95)], 1) if times else None}
    if not dets:
        res.update({"mAP50_95": 0.0, "mAP50": 0.0})
    else:
        with redirect_stdout(io.StringIO()):
            cd = cg.loadRes(dets)
            E = COCOeval(cg, cd, "bbox")  # default maxDets [1, 10, 100], as on the server
            E.evaluate()
            E.accumulate()
            E.summarize()
        res["mAP50_95"], res["mAP50"] = round(float(E.stats[0]), 4), round(float(E.stats[1]), 4)
        res["AP_small_medium_large"] = [round(float(x), 4) for x in E.stats[3:6]]
        prec = E.eval["precision"]  # [T, R, K, A, M]
        res["AP50_95_per_class"] = {}
        for k, cat in enumerate(E.params.catIds):
            p = prec[:, :, k, 0, -1]
            res["AP50_95_per_class"][P.LABELS[cat - 1]] = round(float(p[p > -1].mean()), 4) if (p > -1).any() else None
    n_gt = {}
    for a in gt["annotations"]:
        n_gt[P.LABELS[a["category_id"] - 1]] = n_gt.get(P.LABELS[a["category_id"] - 1], 0) + 1
    res["gt_boxes_per_class"] = n_gt
    print(json.dumps(res, indent=2))
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True, help="e.g. data/org/images/val")
    ap.add_argument("--imgsz", type=int, default=None, help="override the size stored in the model")
    ap.add_argument("--iou", type=float, default=None, help="override the NMS IoU threshold")
    ap.add_argument("--tta", default=None, choices=["none", "flip", "flip-nms"],
                    help="override the test-time augmentation stored in the model")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--procs", type=int, default=4, help="parallel processes (each uses 2 threads)")
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()
    evaluate(a.model, a.images, a.imgsz, a.max_images, a.procs, a.out_json, a.iou,
             None if a.tta is None else ("" if a.tta == "none" else a.tta))


if __name__ == "__main__":
    main()
