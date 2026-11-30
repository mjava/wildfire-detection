"""ONNX Runtime detector for the exported (INT8) model."""
from __future__ import annotations

import json
import os

import numpy as np
import onnxruntime as ort

from .postprocess import decode_outputs, letterbox, select_detections, to_input, unletterbox

DEFAULT_NAMES = ["Fire", "Smoke", "Person"]


class Detector:
    """Run the exported model on RGB images.

    Args:
        model_path: path to .onnx produced by tools/export_int8.py
        imgsz: inference size (long side). Defaults to the size stored in the model metadata.
        conf / iou / max_det: post-processing. Low conf (0.001) maximises mAP.
        tta: test-time augmentation -- horizontal flip (+ extra scales) fused with WBF.
        tta_scales: multipliers of imgsz used when tta=True.
    """

    def __init__(self, model_path, imgsz=None, conf=0.001, iou=0.7, max_det=300, tta=False,
                 tta_scales=(1.0,), threads=None):
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.meta = json.loads(meta["wfd"]) if "wfd" in meta else {}
        self.names = self.meta.get("names", DEFAULT_NAMES)
        self.nl = self.meta.get("nl", 3)
        self.reg_max = self.meta.get("reg_max", 16)
        self.strides = self.meta.get("strides", [8.0, 16.0, 32.0])
        self.imgsz = imgsz or self.meta.get("imgsz", 640)
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.tta, self.tta_scales = tta, tuple(tta_scales)
        self.input_name = self.sess.get_inputs()[0].name
        self.size_bytes = os.path.getsize(model_path)

    def _raw(self, img_rgb: np.ndarray, size: int, flip: bool):
        """One forward pass -> candidate boxes in original image coords + per-class scores."""
        im = img_rgb[:, ::-1] if flip else img_rgb
        lb, r, pad = letterbox(im, size)
        outs = self.sess.run(None, {self.input_name: to_input(lb)})
        boxes, scores = decode_outputs(outs, self.nl, self.reg_max, self.strides)
        return boxes, scores, r, pad

    def _single(self, img_rgb, size, flip):
        h, w = img_rgb.shape[:2]
        boxes, scores, r, pad = self._raw(img_rgb, size, flip)
        b, s, c = select_detections(boxes, scores, self.conf, self.iou, self.max_det)
        b = unletterbox(b, r, pad, (h, w))
        if flip:
            b[:, [0, 2]] = w - b[:, [2, 0]]
        return b, s, c

    def predict(self, img_rgb: np.ndarray):
        """img_rgb: HxWx3 uint8 RGB. Returns (boxes xyxy [K,4] pixels, scores [K], class ids [K])."""
        if not self.tta:
            return self._single(img_rgb, self.imgsz, False)
        from ensemble_boxes import weighted_boxes_fusion

        h, w = img_rgb.shape[:2]
        bl, sl, cl = [], [], []
        for sc in self.tta_scales:
            size = int(round(self.imgsz * sc / 32) * 32)
            for flip in (False, True):
                b, s, c = self._single(img_rgb, size, flip)
                ok = (b[:, 2] > b[:, 0] + 1e-3) & (b[:, 3] > b[:, 1] + 1e-3)  # WBF rejects zero-area boxes
                b, s, c = b[ok], s[ok], c[ok]
                bl.append((b / np.array([w, h, w, h], np.float32)).clip(0, 1).tolist())
                sl.append(s.tolist())
                cl.append(c.tolist())
        b, s, c = weighted_boxes_fusion(bl, sl, cl, iou_thr=0.6, skip_box_thr=self.conf, conf_type="avg")
        order = np.argsort(-s)[: self.max_det]
        return (b[order] * np.array([w, h, w, h])).astype(np.float32), s[order].astype(np.float32), c[order].astype(np.int64)

    def __call__(self, img_rgb: np.ndarray) -> list[dict]:
        b, s, c = self.predict(img_rgb)
        return [
            {"label": self.names[int(ci)], "bbox": [float(v) for v in bi], "score": float(si)}
            for bi, si, ci in zip(b, s, c)
        ]
