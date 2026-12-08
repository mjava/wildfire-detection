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

Scored on the organizer validation split (6,000 images, near-duplicates of train removed) with
`tools/evaluate.py`: predict.py, top 100 per image, pycocotools; latency on Kaggle CPU, 4 processes x 2 threads.

Run ft960 (2026-12-06): COCO YOLO11n init, organizer 100k + D-Fire 8k + Pyro-SDIS 8k (+2,347 pseudo-vehicle
boxes), 960 px, 9 h on 2x T4 (19 epochs, batch 32, SGD lr0 0.01, cosine). COCO vehicles were not added
(download throttled, HTTP 503). Ultralytics val mAP50-95 at the last epoch: 0.355 (still rising slowly).

| Model file | Format | Size (bytes) | imgsz | mAP50-95 | mAP50 | Fire | Smoke | Vehicle | median / p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| ft960 | FP32 ONNX (over size limit) | 10,970,502 | 960 | 0.347 | 0.539 | 0.213 | 0.308 | 0.520 | 502 / 783 |
| ft960 | INT8 QDQ, MinMax, 500 calib | 2,812,180 | 960 | 0.273 | 0.445 | 0.157 | 0.216 | 0.444 | 434 / 727 |
| ft960 | INT8 | 2,812,180 | 800 | 0.274 | 0.448 | 0.159 | 0.229 | 0.434 | 308 / 524 |
| ft960 | INT8 | 2,812,180 | 1120 | 0.256 | 0.426 | 0.145 | 0.184 | 0.438 | 580 / 944 |
| ft960 | Weights-only INT8 (`--method weights-only`) | | 800 | 0.342 | 0.530 | 0.210 | 0.312 | 0.503 | 425 / 694 |
| ft960 | Weights-only INT8, NMS IoU 0.6 | | 800 | 0.342 | 0.541 | 0.212 | 0.313 | 0.501 | 465 / 715 |
| ft960 | Weights-only INT8, NMS IoU 0.5 | | 800 | 0.339 | 0.545 | 0.211 | 0.308 | 0.498 | 457 / 733 |
| ft960 | Weights-only INT8 | | 960 | 0.346 | 0.538 | 0.213 | 0.306 | 0.519 | 613 / 981 |
| ft960 | FP16-stored weights (`export_fp16w`) | | 800 | 0.343 | 0.532 | 0.211 | 0.314 | 0.504 | 448 / 714 |

**Findings:**
- **INT8 lost 7.5 points (21%)** on the fine-tuned model, although it matched FP32 on COCO128. Every class dropped.
  INT8 is also barely faster than FP32 on this CPU (434 vs 502 ms).
- **FP16-stored weights** (`tools/export_fp16w.py`): float weights are stored as FP16 and cast back to FP32 when
  the session loads. On COCO128 (YOLO11n, 3 classes scored): FP32 0.2979, FP16 weights 0.2995, INT8 0.2983;
  file 5.27 MB; same speed as FP32 (constant-folded casts). Verified in the scoring image (ORT 1.29): same
  speed as FP32, top scores within 0.005.
- **Weights-only INT8** (`export_int8 --method weights-only`): per-channel symmetric INT8 weights and INT32
  biases, each followed by DequantizeLinear; activations stay FP32. The scorer counts INT8 by weights
  ("100.0% of weights INT8. Counted as an INT8 model"), so this keeps INT8 status. On COCO128: 0.2988 mAP
  (FP32 0.2979), 2.72 MB. predict.py sets `session.disable_quant_qdq` for these models so ONNX Runtime folds
  the dequantization at load: same speed as FP32 (35.2 vs 35.0 ms); without it, 35% slower.
  - Bug found while building it: INT32 bias scale max/(2^31-1) overflowed in float32 and flipped the sign of
    each layer's largest bias (mAP 0.013). The scale is now max/2^24.
- **Image size:** 800 matches 960 for INT8 and is 30% faster; 1120 is worse.
- **Notebook 05 result:** weights-only INT8 recovers the loss: 0.342 at 800 px vs 0.273 for full INT8 and 0.347
  for FP32 at 960. FP16 weights are no better (0.343) and lose INT8 status. NMS IoU: 0.6 and 0.7 tie
  (0.3419 vs 0.3416, noise); 0.5 is lower on mAP50-95 (0.339) but higher on mAP50. 960 px adds 0.004 but its
  p95 latency on Kaggle's CPU is 981 ms, too close to the ~1 s limit.

- **Flip test-time augmentation** (`predict.py`, model setting `tta`): the mirrored image runs too and the
  predictions are merged. `flip` averages class probabilities and box distances anchor by anchor (the anchor
  grid mirrors exactly because the letterboxed width is a multiple of every stride); `flip-nms` pools both box
  sets before NMS. On COCO128 (YOLO11n w8, 3 classes scored): none 0.2988, flip 0.3069 (+0.8), flip-nms 0.3080
  (+0.9, but mAP50 drops 1.1). Inference time doubles (106 → 218 ms locally; 95 ms median at 640 px in the
  scoring image with 2 threads). Without TTA the output is identical to before.
- **Notebook 06 (wildfire validation, ft960 weights-only INT8):**

  | Variant | mAP50-95 | mAP50 | Fire | Smoke | Vehicle | median / p95 ms (Kaggle CPU) |
  |---|---|---|---|---|---|---|
  | 960, flip | **0.3500** | 0.5406 | 0.2150 | 0.3097 | 0.5253 | 1429 / 2172 |
  | 800, flip | 0.3460 | 0.5331 | 0.2123 | 0.3164 | 0.5092 | 941 / 1467 |
  | 960, no TTA | 0.3460 | 0.5377 | 0.2126 | 0.3061 | 0.5192 | 685 / 1039 |
  | 800, flip-nms | 0.3433 | 0.5267 | 0.2094 | 0.3149 | 0.5054 | 953 / 1462 |
  | 800, no TTA | 0.3416 | 0.5295 | 0.2102 | 0.3120 | 0.5025 | 480 / 761 |

  Flip adds +0.004 at both sizes; 960 adds +0.004; together +0.008 over the submitted 800 px model. Pooling
  with NMS (flip-nms) is worse than averaging per anchor. The server is ~4.4x faster than Kaggle's CPU
  (109 vs 480 ms for w8_800), so 960 + flip should take ~325 ms median and ~500 ms p95 there, ~7 min for the
  5,002 test images with 4 workers.
  (An earlier test in section 0 pooled flip and a 1.2× scale with NMS: -0.3 mAP50-95.)
- **Soft-NMS** (`predict.py`, model setting `soft_nms_sigma`): Gaussian Soft-NMS decays the scores of boxes
  that overlap a kept box by exp(-IoU^2 / sigma) instead of deleting them; boxes below 0.001 are dropped and the
  top 100 kept. On COCO128 with flip (YOLO11n w8, 3 classes): standard NMS 0.3069, sigma 0.3 0.3098, 0.5 0.3074,
  0.7 0.3021; mAP50 drops with every sigma (more near-duplicates in the top 100). Same speed in the scoring image
  (median 145 vs 146 ms).
- **Notebook 06, second run (ft960 weights-only INT8, wildfire validation):**

  | Variant | mAP50-95 | mAP50 | Fire | Smoke | Vehicle | median / p95 ms (Kaggle CPU) |
  |---|---|---|---|---|---|---|
  | 960, flip, standard NMS (first run; LB 0.4302) | **0.3500** | 0.5406 | 0.2150 | 0.3097 | 0.5253 | 1429 / 2172 |
  | 960, flip, Soft-NMS 0.3 | 0.3499 | 0.5536 | 0.2188 | 0.3084 | 0.5226 | 1484 / 2094 |
  | 960, flip, Soft-NMS 0.5 | 0.3480 | 0.5416 | 0.2164 | 0.3060 | 0.5217 | 1472 / 2088 |
  | 960, flip, Soft-NMS 0.2 | 0.3472 | 0.5542 | 0.2172 | 0.3053 | 0.5191 | 1471 / 2135 |
  | 1120, flip, standard NMS | 0.3358 | 0.5293 | 0.2109 | 0.2637 | 0.5328 | 2004 / 2775 |

  Soft-NMS ties standard NMS on mAP50-95 (0.3499 vs 0.3500) and raises mAP50 by 0.013, but the score is mAP50-95:
  kept standard NMS. 1120 px is worse overall: Smoke drops 4.6 points (possibly because large plumes no longer fit the deepest feature level)
  while vehicles gain 0.8. 960 px + flip + standard NMS stays the submission.

Run ft640 (2026-12-07, run 2): continues from ft960_best.pt, 170k organizer train images (notebook 03b pack, no
public replay), 640 px, 9 h on 2x T4 (27 epochs, batch 64, SGD lr0 0.004). Scored by notebook 04 on **the pack's own val
split**, which is not the split above, so these numbers are not directly comparable with ft960:

| Model file | imgsz | NMS IoU | mAP50-95 | mAP50 | Fire | Smoke | Vehicle | median / p95 ms |
|---|---|---|---|---|---|---|---|---|
| ft640 weights-only INT8 | 640 | 0.7 | **0.3650** | 0.5589 | 0.2294 | 0.3614 | 0.5041 | 207 / 374 |
| ft640 weights-only INT8 | 640 | 0.6 | 0.3642 | 0.5679 | 0.2303 | 0.3602 | 0.5022 | 211 / 380 |
| ft640 weights-only INT8 | 640 | 0.5 | 0.3607 | 0.5707 | 0.2289 | 0.3547 | 0.4987 | 218 / 374 |
| ft640 weights-only INT8 | 800 | 0.7 | 0.3553 | 0.5587 | 0.2311 | 0.3128 | 0.5220 | 331 / 536 |
| ft640 weights-only INT8 | 960 | 0.7 | 0.3396 | 0.5532 | 0.2240 | 0.2697 | 0.5253 | 486 / 771 |

Smoke falls sharply with inference size (36.1 → 31.3 → 27.0) while vehicles gain: the model now prefers its
training size. Notebook 06 rescored run 2 on notebook 03's split and got exactly the same numbers for 640 (0.3650,
same per class), so the pack's val split is the same 6,000 images and the table above is comparable with ft960.

Notebook 06, third run (ft640 weights-only INT8, wildfire validation):

| Variant | mAP50-95 | mAP50 | Fire | Smoke | Vehicle | median / p95 ms (Kaggle CPU) |
|---|---|---|---|---|---|---|
| ft640, 640, flip | **0.3700** | 0.5630 | 0.2325 | 0.3652 | 0.5122 | 549 / 918 |
| ft640, 704, flip | 0.3693 | 0.5651 | 0.2368 | 0.3503 | 0.5208 | 644 / 1018 |
| ft640, 640, no TTA (LB 0.4464) | 0.3650 | 0.5589 | 0.2294 | 0.3614 | 0.5041 | 271 / 469 |
| ft640, 576, flip | 0.3648 | 0.5573 | 0.2329 | 0.3635 | 0.4981 | 441 / 780 |
| soup70 (30% ft960 + 70% ft640), 640, flip | 0.3390 | 0.5203 | 0.2105 | 0.3217 | 0.4849 | 531 / 888 |
| soup50, 640, flip | 0.3302 | 0.5081 | 0.2036 | 0.3102 | 0.4768 | 530 / 885 |

Flip adds +0.005 (as for ft960). 640 stays the best size. **Weight averaging hurts** (-3 to -4 points): after 9 h
at a different resolution and on different data, run 2 has moved too far from run 1 for their weights to average
well. Run 2 is +0.015 over run 1 locally (0.365 vs 0.350) and +0.016 on the leaderboard (0.4464 vs 0.4302).

**Ensemble (`predict.py` WBF, `tools/merge_ensemble.py`):** the submission allows one model file, so the member
graphs sit side by side in one ONNX (2 x ~2.7 MB = ~5.5 MB); each keeps its own size and TTA, and the boxes are
merged with weighted box fusion (per class, clusters at IoU > 0.55, score-weighted mean box, score scaled by how
many members found it). COCO128 check (YOLO11n w8 at 640 + 800, both flip): 0.1700 / 0.1716 alone, 0.1899 fused
(+1.8); WBF IoU 0.5 0.1877, 0.65 0.1812, 0.75 0.1799. Runs in the scoring image (128 images, median 271 ms locally).
Single-model output is unchanged. Notebook 08 scores run 1 + run 2 fusions on the wildfire validation split: pending.

**Notebook 08 (run 1 + run 2 ensembles, wildfire validation):** every fusion is worse than run 2 alone.

| Variant | mAP50-95 | mAP50 | Fire | Smoke | Vehicle | median / p95 ms (Kaggle CPU) |
|---|---|---|---|---|---|---|
| B: ft640, 640, flip (LB 0.4546) | **0.3700** | 0.5630 | 0.2325 | 0.3652 | 0.5122 | 604 / 981 |
| A+B (weights 1:2), WBF IoU 0.6 | 0.3614 | 0.5681 | 0.2252 | 0.3463 | 0.5127 | 1875 / 2786 |
| A+B, WBF 0.6 | 0.3602 | 0.5661 | 0.2243 | 0.3395 | 0.5166 | 1875 / 2786 |
| D+B (ft960 at 800), WBF 0.6 | 0.3563 | 0.5619 | 0.2217 | 0.3415 | 0.5057 | 1615 / 2342 |
| A: ft960, 960, flip (LB 0.4302) | 0.3500 | 0.5406 | 0.2150 | 0.3097 | 0.5253 | 1251 / 1999 |
| B+C (C = 50/50 weight average), WBF 0.6 | 0.3514 | 0.5578 | 0.2192 | 0.3447 | 0.4904 | 1211 / 1787 |

The ensembles raise mAP50 slightly (+0.005) but lower mAP50-95: averaging box corners with a less accurate model
blurs the localisation that IoU 0.75-0.95 rewards, and run 1's weaker Smoke drags the fused scores. Higher WBF IoU
is better at every pairing (0.6 > 0.55 > 0.5), i.e. the less merging the better. Not submitted.

Run ft640b (2026-12-08, run 3): continues from ft640_best.pt (run 2) on the same 170k organizer images, 640 px,
9 h on 2x T4 (26 epochs), SGD lr0 0.002 (half of run 2's). Scored by notebook 04 on the same 6,000-image validation split:

| Model file | imgsz | NMS IoU | TTA | mAP50-95 | mAP50 | Fire | Smoke | Vehicle | median / p95 ms (Kaggle CPU) |
|---|---|---|---|---|---|---|---|---|---|
| ft640b weights-only INT8 | 704 | 0.7 | flip | **0.3796** | 0.5784 | 0.2434 | 0.3696 | 0.5259 | 521 / 823 |
| ft640b weights-only INT8 | 704 | 0.7 | - | 0.3746 | 0.5740 | 0.2399 | 0.3660 | 0.5180 | 266 / 437 |
| ft640b weights-only INT8 | 704 | 0.6 | - | 0.3737 | 0.5822 | 0.2399 | 0.3649 | 0.5164 | 263 / 430 |
| ft640b weights-only INT8 | 640 | 0.7 | - | 0.3718 | 0.5683 | 0.2353 | 0.3707 | 0.5094 | 207 / 370 |
| ft640b weights-only INT8 | 704 | 0.5 | - | 0.3704 | 0.5848 | 0.2389 | 0.3596 | 0.5127 | 259 / 450 |
| ft640b weights-only INT8 | 576 | 0.7 | - | 0.3665 | 0.5627 | 0.2351 | 0.3695 | 0.4948 | 180 / 313 |

Run 3 is +0.0068 over run 2 at 640 without TTA (0.3718 vs 0.3650) and +0.0096 for the submitted variants
(0.3796 at 704 + flip vs 0.3700 at 640 + flip). Every class improves. Unlike run 2, 704 px now beats 640
(+0.003: Fire and vehicles gain, Smoke loses 0.005). Flip adds +0.005 again; NMS IoU 0.7 stays best.
Submitted: submission_ft640b_w8_704_flip.zip.

Notebook 06, fourth run (ft640b, wildfire validation):

| Variant | mAP50-95 | mAP50 | Fire | Smoke | Vehicle | median / p95 ms (Kaggle CPU) |
|---|---|---|---|---|---|---|
| ft640b FP32, 704, flip (before quantization) | 0.3796 | 0.5786 | 0.2439 | 0.3689 | 0.5261 | 753 / 1195 |
| ft640b w8, 704, flip (submitted, from notebook 04) | **0.3796** | 0.5784 | 0.2434 | 0.3696 | 0.5259 | 521 / 823 |
| ft640b w8, 736, flip | 0.3765 | 0.5780 | 0.2440 | 0.3555 | 0.5299 | 828 / 1266 |
| ft640b w8, 768, flip | 0.3737 | 0.5766 | 0.2435 | 0.3445 | 0.5331 | 883 / 1397 |

Weights-only INT8 costs nothing measurable on run 3 (0.3796 vs 0.3796; per class within ±0.0007). 704 px is the
peak: above it vehicles keep gaining but Smoke falls 1.4 and 2.5 points, as it did for run 2. ONNX file 2,703,173
bytes; with predict.py 2,716,428 (limit 6,291,456).

## 3. Leaderboard

| Date | File | Local mAP50-95 | Public LB |
|---|---|---|---|
| 2026-12-06 | submission_ft960.zip (full INT8, 960) | 0.273 | 0.3176 |
| 2026-12-06 | submission_w8_800.zip (weights-only INT8, 800) | 0.342 | 0.4183 |
| 2026-12-07 | submission_ft960_w8_960_flip.zip (weights-only INT8, 960, flip TTA) | 0.350 | **0.4302** |
| 2026-12-07 | submission_ft640_w8_640.zip (run 2, weights-only INT8, 640, no TTA; server median 76.8 ms) | 0.365 (pack val split) | **0.4464** |
| 2026-12-07 | submission_ft640_w8_640_flip.zip (run 2, weights-only INT8, 640, flip TTA; server median 178.7 ms) | 0.370 | **0.4546** |
| 2026-12-08 | submission_ft640b_w8_704_flip.zip (run 3, weights-only INT8, 704, flip TTA; server median 208.8 ms, mAP50 0.7092) | 0.380 | **0.4683** |

Server for the w8_800 submission: 2,710,164 bytes, "100.0% of weights INT8. Counted as an INT8 model.",
5,002 test images in 160 s with 4 workers, median 109.1 ms/image (Kaggle CPU: 425 ms), 276,267 detections.
The server is about 4x faster than Kaggle's CPU, so larger inference sizes fit easily in the ~1 s and 28 min limits.
Server for the w8_960_flip submission: 2,711,538 bytes, 100.0% INT8, 5,002 images in 440 s with 4 workers,
median 310.0 ms/image, 284,307 detections. The leaderboard gain (+0.012) is larger than the local one (+0.008).
Organizer reference (Bayes Studio): 0.4623 mAP50-95, 0.6848 mAP50, 2.74 MB, 126.6 ms/image, 99.6% INT8 weights.
