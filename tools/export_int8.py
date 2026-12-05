"""Export an Ultralytics YOLO checkpoint to a fully INT8 (QDQ) ONNX model.

Pipeline: .pt -> fuse BN -> FP32 ONNX with *raw per-level head outputs* (box logits and class
logits as separate outputs) -> ONNX Runtime static quantization (per-channel INT8 weights,
INT8 activations, calibrated on real training images) -> size check (< 6,000,000 bytes).

Usage:
  python -m tools.export_int8 --weights best.pt --calib-dir data/wfd/images/train --out model_int8.onnx
"""
from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn

from predict import letterbox

SIZE_LIMIT = 6_291_456  # bytes: all submitted files together must be strictly below this
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class RawHeadModel(nn.Module):
    """Runs the YOLO graph but returns raw head conv outputs instead of decoded boxes."""

    def __init__(self, det_model):
        super().__init__()
        self.layers = det_model.model
        self.save = det_model.save
        head = self.layers[-1]
        self.nl = head.nl
        # one-to-many branch (YOLO11 / YOLO26 trained with NMS-style assignment)
        self.box_heads, self.cls_heads = head.one2many["box_head"], head.one2many["cls_head"]

    def forward(self, x):
        y = []
        for m in self.layers[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        head = self.layers[-1]
        feats = [x if j == -1 else y[j] for j in head.f]
        return tuple(self.box_heads[i](feats[i]) for i in range(self.nl)) + tuple(
            self.cls_heads[i](feats[i]) for i in range(self.nl)
        )


def export_fp32(weights: str, out: str, imgsz: int, names: list[str] | None):
    from ultralytics import YOLO

    yolo = YOLO(weights)
    det = yolo.model.float().eval().fuse()
    head = det.model[-1]
    model = RawHeadModel(det).eval()
    model_names = list(yolo.names.values()) if isinstance(yolo.names, dict) else list(yolo.names)
    names = names or model_names
    dummy = torch.zeros(1, 3, imgsz, imgsz)
    outs = [f"box{i}" for i in range(head.nl)] + [f"cls{i}" for i in range(head.nl)]
    dyn = {"images": {2: "h", 3: "w"}, **{o: {2: f"{o}_h", 3: f"{o}_w"} for o in outs}}
    with torch.no_grad():
        torch.onnx.export(model, dummy, out, input_names=["images"], output_names=outs,
                          dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
    meta = {"names": names, "nl": head.nl, "reg_max": int(head.reg_max),
            "strides": [float(s) for s in head.stride], "imgsz": imgsz}
    m = onnx.load(out)
    try:
        import onnxslim
        m = onnxslim.slim(m)
    except Exception as e:  # slimming is optional
        print(f"onnxslim skipped: {e}")
    set_meta(m, meta)
    onnx.save(m, out)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"FP32 ONNX: {out} ({os.path.getsize(out)/1e6:.2f} MB, {n_params/1e6:.2f}M params) meta={meta}")
    return meta


def set_meta(model: onnx.ModelProto, meta: dict):
    for p in list(model.metadata_props):
        if p.key == "wfd":
            model.metadata_props.remove(p)
    p = model.metadata_props.add()
    p.key, p.value = "wfd", json.dumps(meta)


def list_images(d: str) -> list[str]:
    return sorted(str(p) for p in Path(d).rglob("*") if p.suffix.lower() in IMG_EXTS)


class CalibReader:
    def __init__(self, paths, imgsz, input_name="images"):
        self.paths, self.imgsz, self.input_name, self.i = paths, imgsz, input_name, 0

    def get_next(self):
        while self.i < len(self.paths):
            p = self.paths[self.i]
            self.i += 1
            im = cv2.imread(p)
            if im is None:
                continue
            lb = letterbox(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), self.imgsz)[0]
            return {self.input_name: np.ascontiguousarray(lb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0}
        return None

    def rewind(self):
        self.i = 0


def quantize(fp32: str, out: str, calib_paths: list[str], imgsz: int, method: str, meta: dict):
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    with tempfile.TemporaryDirectory() as td:
        pre = os.path.join(td, "pre.onnx")
        quant_pre_process(fp32, pre, skip_symbolic_shape=True)
        cm = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
              "percentile": CalibrationMethod.Percentile}[method]
        extra = {"CalibMovingAverage": False}
        if method == "percentile":
            extra["CalibPercentile"] = 99.999
        quantize_static(pre, out, CalibReader(calib_paths, imgsz), quant_format=QuantFormat.QDQ,
                        per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                        calibrate_method=cm, extra_options=extra)
    m = compact(onnx.load(out))
    set_meta(m, {**meta, "quant": {"method": method, "n_calib": len(calib_paths)}})
    onnx.checker.check_model(m)
    onnx.save(m, out)


def compact(model: onnx.ModelProto) -> onnx.ModelProto:
    """Shrink graph overhead (long tensor/node names, value_info, doc strings) -- frees ~0.5 MB."""
    g = model.graph
    keep = {i.name for i in g.input} | {o.name for o in g.output}
    ren, k = {}, 0
    for t in [i.name for i in g.initializer] + [o for n in g.node for o in n.output]:
        if t and t not in keep and t not in ren:
            ren[t] = f"t{k}"
            k += 1
    for i in g.initializer:
        i.name = ren.get(i.name, i.name)
        i.doc_string = ""
    for j, n in enumerate(g.node):
        n.name, n.doc_string = f"n{j}", ""
        for idx, x in enumerate(n.input):
            n.input[idx] = ren.get(x, x)
        for idx, x in enumerate(n.output):
            n.output[idx] = ren.get(x, x)
    del g.value_info[:]
    g.doc_string = model.doc_string = ""
    return model


def check_int8(path: str) -> dict:
    """Report size and confirm every weight initializer feeding a Conv/Gemm is INT8."""
    m = onnx.load(path)
    inits = {i.name: i for i in m.graph.initializer}
    dtypes = {}
    for i in m.graph.initializer:
        name = onnx.TensorProto.DataType.Name(i.data_type)
        n = int(np.prod(i.dims)) if len(i.dims) else 1
        dtypes[name] = dtypes.get(name, 0) + n
    float_weights = []
    produced = {o: n for n in m.graph.node for o in n.output}
    for n in m.graph.node:
        if n.op_type in ("Conv", "Gemm", "MatMul") and len(n.input) > 1:
            w = n.input[1]
            src = produced.get(w)
            if w in inits and inits[w].data_type == onnx.TensorProto.FLOAT:
                float_weights.append(n.name)
            elif src is not None and src.op_type != "DequantizeLinear":
                float_weights.append(n.name)
    size = os.path.getsize(path)
    rep = {"file": path, "bytes": size, "mb": round(size / 1e6, 3), "under_limit": size < SIZE_LIMIT,
           "initializer_elements_by_dtype": dtypes, "float_weight_layers": float_weights}
    print(json.dumps(rep, indent=2))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="model_int8.onnx")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--calib-dir", required=True, help="directory of representative training images")
    ap.add_argument("--n-calib", type=int, default=500)
    ap.add_argument("--method", default="minmax", choices=["minmax", "entropy", "percentile"])
    ap.add_argument("--names", default="Fire,Smoke,Ground vehicle", help="display names, in class-id order")
    ap.add_argument("--keep-fp32", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    names = a.names.split(",") if a.names else None
    fp32 = str(Path(a.out).with_name(Path(a.out).stem + "_fp32.onnx"))
    meta = export_fp32(a.weights, fp32, a.imgsz, names)
    if names and len(names) != len(meta["names"]):
        raise SystemExit(f"--names has {len(names)} entries but model has a different class count")
    paths = list_images(a.calib_dir)
    random.Random(a.seed).shuffle(paths)
    paths = paths[: a.n_calib]
    print(f"Calibrating on {len(paths)} images with {a.method} ...")
    quantize(fp32, a.out, paths, a.imgsz, a.method, meta)
    rep = check_int8(a.out)
    if not a.keep_fp32:
        os.remove(fp32)
    if not rep["under_limit"]:
        raise SystemExit(f"Model is {rep['bytes']} bytes, NOT under {SIZE_LIMIT}")
    if rep["float_weight_layers"]:
        raise SystemExit(f"Non-INT8 weights found: {rep['float_weight_layers'][:5]}")


if __name__ == "__main__":
    main()
