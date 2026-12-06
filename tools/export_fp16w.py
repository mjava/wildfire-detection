"""Export an Ultralytics YOLO checkpoint to ONNX with FP16-stored weights that run in FP32.

Every float weight is stored as FLOAT16 (half the bytes of FP32) and followed by a Cast back
to FLOAT. ONNX Runtime constant-folds those Casts when the session is created, so inference
runs entirely in FP32 with weights rounded to FP16 precision (relative error ~5e-4) -- close
to FP32 accuracy, at about 2 bytes per parameter (YOLO11n: ~5.3 MB, under the 6,291,456-byte
limit). Same raw-head outputs and metadata as tools.export_int8, so predict.py runs it as is.

Usage:
  python -m tools.export_fp16w --weights best.pt --imgsz 800 --out model_fp16w.onnx
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from tools.export_int8 import SIZE_LIMIT, compact, export_fp32, set_meta


def to_fp16_weights(model: onnx.ModelProto, min_elems: int = 16) -> onnx.ModelProto:
    """Replace each FLOAT initializer (>= min_elems values) by a FLOAT16 copy + Cast to FLOAT."""
    g = model.graph
    casts, keep = [], []
    for init in g.initializer:
        n = int(np.prod(init.dims)) if len(init.dims) else 1
        if init.data_type != TensorProto.FLOAT or n < min_elems:
            keep.append(init)
            continue
        arr = numpy_helper.to_array(init)
        if np.abs(arr).max(initial=0) > 65000:  # would overflow FP16: keep it FP32
            keep.append(init)
            continue
        h = numpy_helper.from_array(arr.astype(np.float16), init.name + "__h")
        keep.append(h)
        casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT))
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    return model


def report(path: str) -> dict:
    m = onnx.load(path)
    dtypes = {}
    for i in m.graph.initializer:
        name = TensorProto.DataType.Name(i.data_type)
        dtypes[name] = dtypes.get(name, 0) + (int(np.prod(i.dims)) if len(i.dims) else 1)
    size = os.path.getsize(path)
    rep = {"file": path, "bytes": size, "mb": round(size / 1e6, 3), "under_limit": size < SIZE_LIMIT,
           "initializer_elements_by_dtype": dtypes}
    print(json.dumps(rep, indent=2))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="model_fp16w.onnx")
    ap.add_argument("--imgsz", type=int, default=800, help="default inference size stored in the model")
    ap.add_argument("--names", default="Fire,Smoke,Ground vehicle", help="display names, in class-id order")
    ap.add_argument("--iou", type=float, default=None, help="NMS IoU threshold stored in the model (predict.py default 0.7)")
    ap.add_argument("--keep-fp32", action="store_true")
    a = ap.parse_args()

    names = a.names.split(",") if a.names else None
    fp32 = str(Path(a.out).with_name(Path(a.out).stem + "_fp32.onnx"))
    meta = export_fp32(a.weights, fp32, a.imgsz, names)
    if a.iou:
        meta["iou"] = a.iou
    if names and len(names) != len(meta["names"]):
        raise SystemExit(f"--names has {len(names)} entries but model has a different class count")
    m = compact(to_fp16_weights(onnx.load(fp32)))
    set_meta(m, {**meta, "weights": "fp16"})
    onnx.checker.check_model(m)
    onnx.save(m, a.out)
    rep = report(a.out)
    if not a.keep_fp32:
        os.remove(fp32)
    if not rep["under_limit"]:
        raise SystemExit(f"Model is {rep['bytes']} bytes, NOT under {SIZE_LIMIT}")


if __name__ == "__main__":
    main()
