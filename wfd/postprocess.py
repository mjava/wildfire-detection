"""Pre/post-processing shared by inference, evaluation and calibration.

The INT8 ONNX model returns raw per-level head outputs (box distribution logits and class
logits, kept as separate tensors so they get separate quantization scales). Everything that
has no learned parameters -- DFL expectation, anchor decoding, sigmoid, NMS -- runs here in float.
"""
from __future__ import annotations

import cv2
import numpy as np


def letterbox(img: np.ndarray, size: int, stride: int = 32, color: int = 114):
    """Resize keeping aspect ratio so the long side == size, pad to a stride multiple (centred).

    Returns padded image, scale ratio and (pad_x, pad_y) so boxes can be mapped back.
    """
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    H = int(np.ceil(nh / stride) * stride)
    W = int(np.ceil(nw / stride) * stride)
    px, py = (W - nw) / 2, (H - nh) / 2
    top, left = int(round(py - 0.1)), int(round(px - 0.1))
    bottom, right = H - nh - top, W - nw - left
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(color,) * 3)
    return img, r, (left, top)


def to_input(img_rgb_letterboxed: np.ndarray) -> np.ndarray:
    """HWC uint8 RGB -> NCHW float32 in [0, 1]."""
    x = img_rgb_letterboxed.astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def decode_outputs(outputs: list[np.ndarray], nl: int, reg_max: int, strides: list[float]):
    """Raw head outputs -> (boxes_xyxy [N,4] in input pixels, scores [N,nc]).

    outputs: [box_l0..box_l{nl-1}, cls_l0..cls_l{nl-1}], each (1, C, h, w).
    """
    boxes_all, scores_all = [], []
    for i in range(nl):
        box, cls = outputs[i][0], outputs[nl + i][0]
        _, h, w = box.shape
        box = box.reshape(4, reg_max, h * w) if reg_max > 1 else box.reshape(4, 1, h * w)
        if reg_max > 1:  # DFL: softmax over bins, then expectation (fixed arange weights, no params)
            box = box - box.max(axis=1, keepdims=True)
            e = np.exp(box)
            dist = (e / e.sum(axis=1, keepdims=True) * np.arange(reg_max, dtype=np.float32)[None, :, None]).sum(1)
        else:
            dist = box[:, 0]
        ys, xs = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        ax, ay = xs.reshape(-1) + 0.5, ys.reshape(-1) + 0.5
        s = strides[i]
        x1, y1 = (ax - dist[0]) * s, (ay - dist[1]) * s
        x2, y2 = (ax + dist[2]) * s, (ay + dist[3]) * s
        boxes_all.append(np.stack([x1, y1, x2, y2], 1))
        scores_all.append(_sigmoid(cls.reshape(cls.shape[0], -1).T))
    return np.concatenate(boxes_all, 0), np.concatenate(scores_all, 0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Plain greedy NMS. boxes (N,4) xyxy, returns kept indices sorted by score."""
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1, yy1 = np.maximum(x1[i], x1[rest]), np.maximum(y1[i], y1[rest])
        xx2, yy2 = np.minimum(x2[i], x2[rest]), np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def select_detections(boxes, scores, conf=0.001, iou=0.7, max_det=300, multi_label=True, max_candidates=30000):
    """Score threshold + class-aware NMS. Returns (boxes [K,4], scores [K], classes [K])."""
    if multi_label:  # one candidate per (anchor, class) above threshold -- best for mAP
        ai, ci = np.nonzero(scores > conf)
        sc = scores[ai, ci]
    else:
        ci = scores.argmax(1)
        sc = scores[np.arange(len(scores)), ci]
        ai = np.nonzero(sc > conf)[0]
        ci, sc = ci[ai], sc[ai]
    if sc.size == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    if sc.size > max_candidates:
        top = np.argpartition(-sc, max_candidates)[:max_candidates]
        ai, ci, sc = ai[top], ci[top], sc[top]
    b = boxes[ai]
    offset = ci[:, None].astype(np.float32) * 7680.0  # class-aware NMS via coordinate offset
    keep = nms(b + offset, sc, iou)[:max_det]
    return b[keep], sc[keep], ci[keep]


def unletterbox(boxes: np.ndarray, r: float, pad: tuple[int, int], orig_hw: tuple[int, int]) -> np.ndarray:
    boxes = boxes.copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / r
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / r
    h, w = orig_hw
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes
