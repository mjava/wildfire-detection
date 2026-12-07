"""Submission entry point: load_model(model_path) and predict(model, image).

Self-contained (numpy + cv2 + onnxruntime only) so it runs unchanged on the scoring server:
8-core CPU, 4 processes x 2 threads, no GPU, no internet.

The ONNX model (tools/export_int8.py) outputs raw per-level head tensors; box decoding (DFL),
sigmoid and class-aware NMS run here in float -- they have no learned parameters.
Optional test-time augmentation (model metadata "tta" or env WFD_TTA): "flip" also runs the
mirrored image and averages both predictions anchor by anchor; "flip-nms" pools both box sets
before NMS.
Optional ensemble (tools/merge_ensemble.py): one ONNX file holding several member graphs side by side, each
with its own settings; every member predicts and the boxes are fused with weighted box fusion (WBF).
Optional Soft-NMS (metadata "soft_nms_sigma" or env WFD_SOFT_NMS_SIGMA, e.g. 0.5): instead of deleting
boxes that overlap a kept box, their scores decay by exp(-IoU^2 / sigma) (Gaussian Soft-NMS).

Local use:
  python predict.py --model model.onnx --source images/ --out detections.json
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import onnxruntime as ort

LABELS = ("Fire", "Smoke", "Ground vehicle")  # class ids 0, 1, 2 -- exact strings the scorer expects
CONF = 0.001      # keep low-confidence boxes: mAP rewards ranking, dropping them only lowers recall
IOU = 0.7         # NMS IoU threshold
MAX_DET = 100     # the scorer evaluates the top 100 per image
MAX_CANDIDATES = 30000
THREADS = 2       # each scoring process is pinned to 2 cores


def _session(model_path: str, fold_dequantize: bool = False):
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if fold_dequantize:  # weights-only INT8: dequantize the weights once at load, then run in FP32
        so.add_session_config_entry("session.disable_quant_qdq", "1")
    return ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])


def _settings(sess, cfg, names, env=True):
    e = os.environ.get if env else (lambda k, d=None: d)
    return {
        "sess": sess,
        "input": cfg.get("input", sess.get_inputs()[0].name),
        "outputs": cfg.get("outputs"),
        "names": names,
        "nl": cfg.get("nl", 3),
        "reg_max": cfg.get("reg_max", 16),
        "strides": cfg.get("strides", [8.0, 16.0, 32.0]),
        "imgsz": int(e("WFD_IMGSZ", cfg.get("imgsz", 640))),
        "iou": float(e("WFD_IOU", cfg.get("iou", IOU))),
        "tta": e("WFD_TTA", cfg.get("tta", "")),
        "soft_nms_sigma": float(e("WFD_SOFT_NMS_SIGMA", cfg.get("soft_nms_sigma", 0)) or 0),
    }


def load_model(model_path: str):
    sess = _session(model_path)
    meta = sess.get_modelmeta().custom_metadata_map
    cfg = json.loads(meta["wfd"]) if "wfd" in meta else {}
    if cfg.get("quant", {}).get("method") == "weights-only":
        sess = _session(model_path, fold_dequantize=True)
    names = cfg.get("names") or list(LABELS)
    if "ensemble" not in cfg:
        return _settings(sess, cfg, names)
    members = [_settings(sess, c, names, env=False) for c in cfg["ensemble"]]
    for m in members:  # a run must feed every graph input: the other members get a tiny dummy image
        m["dummy"] = {o["input"]: np.zeros((1, 3, 32, 32), np.float32) for o in members if o is not m}
        m["weight"] = float(next(c for c in cfg["ensemble"] if c["input"] == m["input"]).get("weight", 1.0))
    return {"members": members, "names": names, "wbf_iou": float(os.environ.get("WFD_WBF_IOU", cfg.get("wbf_iou", 0.55)))}


def letterbox(img, size, stride=32, color=114):
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    H, W = int(np.ceil(nh / stride) * stride), int(np.ceil(nw / stride) * stride)
    top, left = (H - nh) // 2, (W - nw) // 2
    img = cv2.copyMakeBorder(img, top, H - nh - top, left, W - nw - left, cv2.BORDER_CONSTANT,
                             value=(color, color, color))
    return img, r, left, top


def head(outs, nl, reg_max):
    """Raw head outputs -> per level (dist [4,h,w] in stride units, class probs [C,h,w])."""
    proj = np.arange(reg_max, dtype=np.float32)[None, :, None, None]
    levels = []
    for i in range(nl):
        box, cls = outs[i][0], outs[nl + i][0]
        if reg_max > 1:  # DFL: softmax over bins, then expectation
            b = box.reshape(4, reg_max, *box.shape[1:])
            b = np.exp(b - b.max(axis=1, keepdims=True))
            dist = (b / b.sum(axis=1, keepdims=True) * proj).sum(1)
        else:
            dist = box
        levels.append((dist, 1.0 / (1.0 + np.exp(-np.clip(cls, -50, 50)))))
    return levels


def unflip(levels):
    """Predictions on a horizontally mirrored input -> predictions for the original input.
    The anchor grid mirrors exactly (the letterboxed width is a multiple of every stride);
    the left and right distances swap."""
    return [(d[[2, 1, 0, 3], :, ::-1], p[:, :, ::-1]) for d, p in levels]


def decode(levels, strides):
    boxes, scores = [], []
    for (dist, prob), s in zip(levels, strides):
        _, h, w = dist.shape
        dist = dist.reshape(4, h * w)
        ys, xs = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        ax, ay = xs.reshape(-1) + 0.5, ys.reshape(-1) + 0.5
        boxes.append(np.stack([(ax - dist[0]) * s, (ay - dist[1]) * s, (ax + dist[2]) * s, (ay + dist[3]) * s], 1))
        scores.append(prob.reshape(prob.shape[0], -1).T)
    return np.concatenate(boxes), np.concatenate(scores)


def nms(boxes, scores, iou_thr, max_det=MAX_DET):
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if len(keep) >= max_det:
            break
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        order = rest[inter / (areas[i] + areas[rest] - inter + 1e-9) <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def soft_nms(boxes, scores, sigma):
    """Gaussian Soft-NMS: -> (indices of the top MAX_DET boxes, their decayed scores)."""
    scores = scores.astype(np.float32).copy()
    idx = np.arange(len(scores))
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    keep, kept = [], []
    while idx.size and len(keep) < MAX_DET:
        j = int(scores.argmax())
        i = idx[j]
        keep.append(i)
        kept.append(scores[j])
        idx, scores = np.delete(idx, j), np.delete(scores, j)
        iw = np.clip(np.minimum(x2[i], x2[idx]) - np.maximum(x1[i], x1[idx]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[idx]) - np.maximum(y1[i], y1[idx]), 0, None)
        inter = iw * ih
        iou = inter / (areas[i] + areas[idx] - inter + 1e-9)
        scores *= np.exp(-(iou * iou) / sigma)
        live = scores > CONF  # boxes decayed below the confidence floor are dropped
        idx, scores = idx[live], scores[live]
    return np.asarray(keep, dtype=np.int64), np.asarray(kept, dtype=np.float32)


def wbf(preds, weights, iou_thr, max_det=MAX_DET):
    """Weighted box fusion of several models' boxes (each: boxes, scores, classes), per class.
    Boxes are clustered greedily by score (IoU with the cluster's fused box > iou_thr); the fused box is the
    score-weighted mean, its score the mean member score scaled down when fewer than all models found it."""
    n = len(preds)
    wsum = float(sum(weights))
    B = np.concatenate([p[0] for p in preds]).astype(np.float32)
    S = np.concatenate([p[1] * w for p, w in zip(preds, weights)]).astype(np.float32)
    C = np.concatenate([p[2] for p in preds])
    ob, osc, oc = [], [], []
    for c in np.unique(C):
        idx = np.nonzero(C == c)[0]
        idx = idx[np.argsort(-S[idx], kind="stable")]
        k = 0
        fused = np.zeros((len(idx), 4), np.float32)
        acc = np.zeros((len(idx), 4), np.float32)
        ssum = np.zeros(len(idx), np.float32)
        cnt = np.zeros(len(idx), np.int64)
        for j in idx:
            b, s = B[j], S[j]
            m = -1
            if k:
                f = fused[:k]
                iw = np.clip(np.minimum(f[:, 2], b[2]) - np.maximum(f[:, 0], b[0]), 0, None)
                ih = np.clip(np.minimum(f[:, 3], b[3]) - np.maximum(f[:, 1], b[1]), 0, None)
                inter = iw * ih
                union = (f[:, 2] - f[:, 0]) * (f[:, 3] - f[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
                iou = inter / (union + 1e-9)
                best = int(iou.argmax())
                if iou[best] > iou_thr:
                    m = best
            if m < 0:
                m, k = k, k + 1
            acc[m] += b * s
            ssum[m] += s
            cnt[m] += 1
            fused[m] = acc[m] / max(ssum[m], 1e-12)
        ob.append(fused[:k])
        osc.append(ssum[:k] / cnt[:k] * np.minimum(cnt[:k], n) / wsum)
        oc.append(np.full(k, c, C.dtype))
    if not ob:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    b, s, c = np.concatenate(ob), np.concatenate(osc), np.concatenate(oc)
    top = np.argsort(-s, kind="stable")[:max_det]
    return b[top], s[top], c[top]


def predict_arrays(model, image):
    """-> boxes [K,4] xyxy original pixels, scores [K], class ids [K] (sorted by score)."""
    if "members" in model:
        preds = [predict_arrays(m, image) for m in model["members"]]
        return wbf(preds, [m["weight"] for m in model["members"]], model["wbf_iou"])
    if image.ndim == 2:
        image = np.stack([image] * 3, -1)
    elif image.shape[2] == 4:
        image = image[:, :, :3]
    h, w = image.shape[:2]
    lb, r, left, top = letterbox(np.ascontiguousarray(image), model["imgsz"])
    x = np.ascontiguousarray(lb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    run = lambda t: head(model["sess"].run(model.get("outputs"), {model["input"]: t, **model.get("dummy", {})}),
                         model["nl"], model["reg_max"])
    levels, tta = run(x), model.get("tta", "")
    if tta == "flip":  # average the two predictions anchor by anchor
        f = unflip(run(np.ascontiguousarray(x[..., ::-1])))
        levels = [((d + df) / 2, (p + pf) / 2) for (d, p), (df, pf) in zip(levels, f)]
    boxes, scores = decode(levels, model["strides"])
    if tta == "flip-nms":  # pool both box sets; NMS below merges them
        fb, fs = decode(unflip(run(np.ascontiguousarray(x[..., ::-1]))), model["strides"])
        boxes, scores = np.concatenate([boxes, fb]), np.concatenate([scores, fs])
    ai, ci = np.nonzero(scores > CONF)  # one candidate per (anchor, class)
    sc = scores[ai, ci]
    if sc.size == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    if sc.size > MAX_CANDIDATES:
        top_k = np.argpartition(-sc, MAX_CANDIDATES)[:MAX_CANDIDATES]
        ai, ci, sc = ai[top_k], ci[top_k], sc[top_k]
    b = boxes[ai]
    shifted = b + ci[:, None].astype(np.float32) * 8192.0  # class-aware via offset
    if model.get("soft_nms_sigma"):
        keep, new_sc = soft_nms(shifted, sc, model["soft_nms_sigma"])
        b, sc, ci = b[keep], new_sc, ci[keep]
    else:
        keep = nms(shifted, sc, model.get("iou", IOU))
        b, sc, ci = b[keep], sc[keep], ci[keep]
    b[:, [0, 2]] = ((b[:, [0, 2]] - left) / r).clip(0, w)
    b[:, [1, 3]] = ((b[:, [1, 3]] - top) / r).clip(0, h)
    return b, sc, ci


def predict(model, image):
    """image: HxWx3 uint8 RGB at original resolution. Returns [{"label", "box", "score"}, ...]."""
    b, s, c = predict_arrays(model, image)
    names = model["names"]
    out = []
    for bi, si, ci in zip(b, s, c):
        label = names[int(ci)] if int(ci) < len(names) else None
        if label not in LABELS or bi[2] <= bi[0] or bi[3] <= bi[1]:
            continue  # unknown class or degenerate box
        out.append({"label": label, "box": [float(v) for v in bi], "score": float(si)})
    return out


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True, help="image file or directory")
    ap.add_argument("--out", default="detections.json")
    a = ap.parse_args()
    m = load_model(a.model)
    src = Path(a.source)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in exts) if src.is_dir() else [src]
    res = [{"image": str(p), "detections": predict(m, cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))}
           for p in files]
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{len(files)} images, {sum(len(r['detections']) for r in res)} detections -> {a.out}")
