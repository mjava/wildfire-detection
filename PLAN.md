# Plan

**Key dates and resources:**
- **Deadline:** Tuesday 2026-12-08.
- **Organizer data:** arrives Friday 2026-12-04.
- **Compute:** Kaggle T4 only, about 30 GPU-hours a week and 12 hours max per session.
- **Metric:** COCO mAP@0.50:0.95 on a hidden test set. The model file must be under 6 MB with INT8 parameters.

## Decisions

1. **Model: YOLO11n from COCO-pretrained weights.**
   - On a COCO sample in our own pipeline it scored 0.494 mAP after INT8, against 0.470 for YOLO26n.
   - A custom-width model trained from scratch would lose its pretrained weights, so we are not doing that.
   - Challenger, only if time allows: YOLO11s pruned to about 5M parameters.
2. **Size:** the INT8 YOLO11n file is about 2.8 MB, roughly 1.08 bytes per parameter after graph compaction.
   That leaves room for about 5.4M parameters under 6,000,000 bytes.
3. **Quantization:**
   - The model is cut before box decoding, so box logits and class logits are separate outputs with separate scales.
   - ONNX Runtime QDQ: per-channel INT8 weights, INT8 activations, INT32 biases.
   - Calibration uses 500 training images.
   - The INT8 file itself is scored with pycocotools.
4. **Data before Friday:** about 45k images at 640 px, from D-Fire (all), Pyro-SDIS (12k) and COCO persons (12k).
   People in the fire/smoke images are labelled by YOLO11x at conf ≥ 0.5.
5. **Training:** pretrain at 640, time-boxed. Then fine-tune on organizer data at 960 with about 30% replay of public data.
   Every model choice is made on a holdout of the organizer data.
6. **Inference:** conf 0.001 and max 300 detections per image. Flip-TTA with WBF stays only if it helps on organizer validation data.

## Schedule

### Monday (today)
- [x] Code: data import, pseudo-labelling, training wrapper, INT8 export, pycocotools evaluation, inference script.
- [x] Pipeline tested end to end on CPU with a toy dataset.
- [ ] Kaggle notebook 01 (CPU): build the dataset, about 1 hour.
- [ ] Kaggle notebook 02 (T4): pseudo-label people, pretrain for 8.5 h, export INT8, evaluate. About 9.5 GPU-hours, overnight.
- [ ] Send the organizers these questions:
  - Must activations also be INT8?
  - Which file format is accepted?
  - Is the limit 6,000,000 bytes?
  - May decoding, NMS and TTA run in the script?
  - What kind of images are in the test set?

### Tuesday to Thursday
- Read the pretraining results and fill in EXPERIMENTS.md.
- Compare calibration methods, inference size and TTA on CPU. This costs no GPU quota.
- If quota remains, optionally run the 640→960 public fine-tune.
- Write the organizer-data importer once its format is known.

### Friday (data arrives)
- Import the data and check the class mapping and box style against our labels.
- Make a stratified 15% holdout.
- Fine-tune at 960 from the pretrained model, and from plain COCO YOLO11n as a control. About 4 h each.

### Saturday to Monday
- Pick the best run on the holdout.
- Optionally do a final short fine-tune on all organizer data, including the holdout, with the same recipe.
- Tune the inference settings.

### Tuesday (deadline)
- Package the submission: model, `infer.py`, code, experiment log, technical summary.

## Kaggle GPU budget

| Stage | Hours |
|---|---|
| Pretraining run (notebook 02) | ~9.5 |
| Fine-tunes after Friday (2–3 runs) | 8–12 |
| Reserve | ~8 |
