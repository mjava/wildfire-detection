# Experiment log

All mAP values come from pycocotools (COCO protocol, mAP@0.50:0.95, top 100 detections per image).
They are measured on the exported ONNX file unless noted.

## 0. Pipeline validation (CPU, before training)

Data: COCO128 with the 80 COCO classes, 640 px. Calibration used the same 128 images, so the INT8 numbers are slightly optimistic.

| Model | Format | Size (bytes) | mAP50-95 | mAP50 |
|---|---|---|---|---|
| YOLO11n (COCO) | Ultralytics val, .pt (reference) | — | 0.506 | 0.674 |
| YOLO11n (COCO) | FP32 ONNX, our decode/NMS | 10.9M | 0.492 | 0.667 |
| YOLO11n (COCO) | INT8 QDQ, MinMax, per-channel | 3.43M | 0.494 | 0.653 |
| YOLO11n (COCO) | INT8 + flip-TTA @1.0/1.2 | 3.43M | 0.491 | 0.670 |
| YOLO26n (COCO) | FP32 ONNX, one-to-many head + NMS | — | 0.483 | 0.646 |
| YOLO26n (COCO) | INT8 QDQ | 2.65M | 0.470 | 0.648 |

**Findings:**
- **Evaluation:** our FP32 evaluation is within about 1.4 points of Ultralytics' own mAP. Ultralytics uses its own AP interpolation, and pycocotools is the official metric.
- **Quantization:** losing about 0 to 1.5 mAP is fine for now. Re-measure on wildfire data.
- **Size:** graph compaction (short tensor names, no value_info) cut a 3-class YOLO11n from 3.85 MB to 2.81 MB, with identical mAP.

## 1. Public pretraining

_To fill in from the `kaggle/02_pretrain.ipynb` outputs (`out/eval_*.json`)._

| Run | Data | imgsz | Time | FP32 mAP | INT8 mAP | Fire | Smoke | Class 2 | Size |
|---|---|---|---|---|---|---|---|---|---|
| pre640 | D-Fire + Pyro 12k + COCO-person 12k + pseudo-person (commit 3b829b8) | 640 | 8.5 h | | | | | (person) | |

The challenge brief changed on 2026-12-05: class 2 is now **Ground vehicle**, not Person. The pre640 checkpoint is
still used as the initialization, because its fire/smoke features carry over and its class-2 head is retrained.

## 2. Fine-tuning on organizer data

Scored on the 15% organizer holdout with `tools/evaluate.py` (predict.py, top 100 per image, pycocotools).

| Run | Init | Data | imgsz | INT8 mAP | Fire | Smoke | Vehicle | ms/img (2 thr) | Public LB |
|---|---|---|---|---|---|---|---|---|---|
| baseline | pre640 (no fine-tune) | — | 640 | | | | — | | |
| ft960 | pre640 | org + replay + COCO vehicles + pseudo-vehicles | 960 | | | | | | |
