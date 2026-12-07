"""Merge several exported models into ONE ONNX file for a prediction ensemble.

The submission allows a single model file, so the member graphs are put side by side in one graph (names
prefixed m0_, m1_, ...; each keeps its own input). Each member keeps its own settings (inference size, TTA,
NMS IoU, read from its "wfd" metadata); predict.py runs every member and fuses the boxes with weighted box
fusion (WBF).

  python -m tools.merge_ensemble --models ft960_w8_960_flip.onnx ft640_w8_640_flip.onnx --out ens.onnx \
      [--weights 1 1] [--wbf-iou 0.55]
"""
from __future__ import annotations

import argparse
import json

import onnx
from onnx import compose, helper


def _cfg(m: onnx.ModelProto) -> dict:
    meta = {p.key: p.value for p in m.metadata_props}
    return json.loads(meta.get("wfd", "{}"))


def merge(paths: list[str], out: str, weights: list[float] | None = None, wbf_iou: float = 0.55,
          skip_box_thr: float = 0.0):
    models = [onnx.load(p) for p in paths]
    weights = weights or [1.0] * len(models)
    opset = max(o.version for m in models for o in m.opset_import if o.domain in ("", "ai.onnx"))
    members, nodes, inits, inputs, outputs, vinfo = [], [], [], [], [], []
    for i, (p, m) in enumerate(zip(paths, models)):
        cfg = _cfg(m)
        m = compose.add_prefix(m, f"m{i}_")
        g = m.graph
        nodes += g.node
        inits += g.initializer
        inputs += [x for x in g.input if x.name not in {t.name for t in g.initializer}]
        outputs += g.output
        vinfo += g.value_info
        members.append({**{k: v for k, v in cfg.items() if k != "quant"}, "source": p.split("/")[-1],
                        "input": [x.name for x in g.input][0], "outputs": [o.name for o in g.output],
                        "weight": float(weights[i])})
    graph = helper.make_graph(nodes, "wfd_ensemble", inputs, outputs, initializer=inits, value_info=vinfo)
    merged = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)],
                               producer_name="wfd.merge_ensemble")
    merged.ir_version = max(m.ir_version for m in models)
    onnx.checker.check_model(merged)
    quant = {_cfg(m).get("quant", {}).get("method") for m in models}
    meta = {"names": _cfg(models[0]).get("names"), "ensemble": members, "wbf_iou": wbf_iou,
            "skip_box_thr": skip_box_thr}
    if quant == {"weights-only"}:
        meta["quant"] = {"method": "weights-only"}
    p = merged.metadata_props.add()
    p.key, p.value = "wfd", json.dumps(meta)
    onnx.save(merged, out)
    return out, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--wbf-iou", type=float, default=0.55)
    a = ap.parse_args()
    out, meta = merge(a.models, a.out, a.weights, a.wbf_iou)
    import os
    print(out, f"{os.path.getsize(out):,d} bytes", json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
