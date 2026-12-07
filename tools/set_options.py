"""Change the inference settings stored in an exported model, without re-exporting it.

  python -m tools.set_options --model ft960_w8_800.onnx --out ft960_w8_960_flip.onnx --imgsz 960 --tta flip
predict.py reads these from the model's "wfd" metadata: imgsz (inference size), iou (NMS IoU threshold)
tta ("", "flip" or "flip-nms") and soft_nms_sigma (Gaussian Soft-NMS; absent = standard NMS). The weights are untouched.
"""
from __future__ import annotations

import argparse
import json

import onnx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--iou", type=float, default=None)
    ap.add_argument("--tta", default=None, choices=["none", "flip", "flip-nms"])
    ap.add_argument("--soft-nms-sigma", type=float, default=None, help="Gaussian Soft-NMS sigma; 0 = standard NMS")
    a = ap.parse_args()
    m = onnx.load(a.model)
    props = {p.key: p for p in m.metadata_props}
    meta = json.loads(props["wfd"].value) if "wfd" in props else {}
    if a.imgsz:
        meta["imgsz"] = a.imgsz
    if a.iou:
        meta["iou"] = a.iou
    if a.tta is not None:
        meta.pop("tta", None) if a.tta == "none" else meta.update(tta=a.tta)
    if a.soft_nms_sigma is not None:
        meta.pop("soft_nms_sigma", None) if a.soft_nms_sigma == 0 else meta.update(soft_nms_sigma=a.soft_nms_sigma)
    if "wfd" in props:
        m.metadata_props.remove(props["wfd"])
    p = m.metadata_props.add()
    p.key, p.value = "wfd", json.dumps(meta)
    onnx.save(m, a.out)
    print(a.out, meta)


if __name__ == "__main__":
    main()
