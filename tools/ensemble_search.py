"""Score models and their WBF ensembles on a validation set, predicting with each model only once.

Each member model (an exported ONNX with its own size/TTA settings) predicts every image once; the boxes
are cached, then every requested fusion is computed from the cache with predict.wbf and scored with the same
pycocotools setup as tools/evaluate.py. Ensemble latency is the sum of its members' latencies.

  python -m tools.ensemble_search --images val/images --members A=a.onnx B=b.onnx \
      --fusions A+B A+B:1,2 --wbf-iou 0.55 --out-json ens.json
"""
from __future__ import annotations

import argparse
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import predict as P
from tools.evaluate import IMG_EXTS, build_gt

_M = None


def _init(path):
    global _M
    _M = P.load_model(path)


def _run(p):
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    t = time.perf_counter()
    b, s, c = P.predict_arrays(_M, im)
    return time.perf_counter() - t, (b.astype(np.float32), s.astype(np.float32), c.astype(np.int64))


def predict_all(model, paths, procs=4):
    with ProcessPoolExecutor(procs, initializer=_init, initargs=(model,)) as ex:
        out = list(ex.map(_run, paths, chunksize=8))
    return [o[1] for o in out], np.array([o[0] for o in out])


def score(gt, preds):
    dets = []
    for img_id, (b, s, c) in enumerate(preds, 1):
        ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1]) & (c < 3)
        for bi, si, ci in zip(b[ok], s[ok], c[ok]):
            dets.append({"image_id": img_id, "category_id": int(ci) + 1, "score": float(si),
                         "bbox": [float(bi[0]), float(bi[1]), float(bi[2] - bi[0]), float(bi[3] - bi[1])]})
    with redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = gt
        cg.createIndex()
        if not dets:
            return {"mAP50_95": 0.0, "mAP50": 0.0}
        E = COCOeval(cg, cg.loadRes(dets), "bbox")
        E.evaluate()
        E.accumulate()
        E.summarize()
    prec = E.eval["precision"]
    per = {}
    for k, cat in enumerate(E.params.catIds):
        p = prec[:, :, k, 0, -1]
        per[P.LABELS[cat - 1]] = round(float(p[p > -1].mean()), 4) if (p > -1).any() else None
    return {"mAP50_95": round(float(E.stats[0]), 4), "mAP50": round(float(E.stats[1]), 4), "AP50_95_per_class": per}


def parse_fusion(spec):
    """'A+B' or 'A+B:1,2' -> (names, weights)"""
    names, _, w = spec.partition(":")
    names = names.split("+")
    weights = [float(x) for x in w.split(",")] if w else [1.0] * len(names)
    assert len(weights) == len(names), spec
    return names, weights


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", required=True)
    ap.add_argument("--members", nargs="+", required=True, help="NAME=model.onnx")
    ap.add_argument("--fusions", nargs="+", default=[], help="A+B or A+B:1,2 (weights)")
    ap.add_argument("--wbf-iou", nargs="+", type=float, default=[0.55])
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    paths = sorted(p for p in Path(a.images).rglob("*") if p.suffix.lower() in IMG_EXTS)
    if a.max_images:
        paths = paths[:: max(1, len(paths) // a.max_images)][: a.max_images]
    gt = build_gt(paths)
    members = dict(m.split("=", 1) for m in a.members)
    cache, lat, rows = {}, {}, []
    for name, path in members.items():
        t0 = time.time()
        cache[name], lat[name] = predict_all(path, paths, a.procs)
        r = {"name": name, "model": path, **score(gt, cache[name]),
             "median_ms": round(1000 * float(np.median(lat[name])), 1),
             "p95_ms": round(1000 * float(np.percentile(lat[name], 95)), 1)}
        rows.append(r)
        print(json.dumps(r), f"({time.time() - t0:.0f}s)", flush=True)
    for spec in a.fusions:
        names, weights = parse_fusion(spec)
        tot = sum(lat[n] for n in names)
        for t in a.wbf_iou:
            fused = [P.wbf([cache[n][i] for n in names], weights, t) for i in range(len(paths))]
            r = {"name": f"{spec}@{t}", "members": names, "weights": weights, "wbf_iou": t, **score(gt, fused),
                 "median_ms": round(1000 * float(np.median(tot)), 1), "p95_ms": round(1000 * float(np.percentile(tot, 95)), 1)}
            rows.append(r)
            print(json.dumps(r), flush=True)
    rows.sort(key=lambda r: -r["mAP50_95"])
    print("\nranked:")
    for r in rows:
        print(f"{r['name']:28s} mAP50-95 {r['mAP50_95']:.4f}  mAP50 {r['mAP50']:.4f}  {r.get('AP50_95_per_class')}"
              f"  median {r['median_ms']} ms  p95 {r['p95_ms']} ms")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps({"n_images": len(paths), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
