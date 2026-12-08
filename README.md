# wildfire-detection

Fire / Smoke / Ground-vehicle object detector for the Bayes Studio hackathon. The goal is the highest COCO
mAP@0.50:0.95 with a submission (predict.py + model) **strictly below 6,291,456 bytes**, scored on an
8-core CPU server (4 processes × 2 threads).

**Approach:**
- **Model:** YOLO11n. It is pretrained on public fire/smoke data (D-Fire, Pyro-SDIS) plus COCO vehicles, then fine-tuned on the organizer data at 960 px.
- **Missing vehicle labels:** cars and trucks in the public fire images were never labelled. A large COCO model adds those boxes (pseudo-labels).
- **Grayscale:** 5% of training images are stored as grayscale, because the test set contains some thermal/grayscale images.
- **Export:** weights-only INT8. Weights are per-channel INT8 and biases INT32; activations stay FP32 (full INT8 with quantized activations cost 7.5 mAP points).
- **Post-processing:** box decoding (DFL), sigmoid and NMS run in float inside `predict.py`. These steps have no learned parameters.
- **Optional test-time augmentation:** `flip` also runs the mirrored image and averages the two predictions anchor by anchor.

See [EXPERIMENTS.md](EXPERIMENTS.md) for results.

## Layout

| Path | What it does |
|---|---|
| `predict.py` | Submission entry point: `load_model(path)`, `predict(model, rgb_image)` → `[{"label", "box", "score"}]`. Uses only numpy, cv2 and onnxruntime. |
| `data_prep/prepare_yolo_folder.py` | Imports any YOLO folder (organizer data, D-Fire) with a class map, holdout split and grayscale share |
| `data_prep/prepare_pyro_sdis.py`, `prepare_coco_vehicle.py` | Public data importers |
| `data_prep/copy_subset.py` | Replays a capped subset of public data into the fine-tuning set |
| `tools/pseudo_label_vehicle.py` | Adds car/bus/truck boxes to public fire/smoke images using YOLO11x (inference only) |
| `tools/train.py` | Ultralytics training wrapper (time-boxed) |
| `tools/export_fp16w.py` | `.pt` → ONNX with FP16-stored weights (cast to FP32 at load): about FP32 accuracy at ~5.2 MB |
| `tools/export_int8.py` | `.pt` → ONNX with raw head outputs → INT8 (calibrated QDQ, or `--method weights-only`: INT8 weights, FP32 activations); checks size and that every weight is INT8 |
| `tools/evaluate.py` | Scores the model the way the server does: `predict.py`, pycocotools, top 100 detections, latency on 2 threads |
| `tools/set_options.py` | Changes the settings stored in a model (inference size, NMS IoU, TTA) without re-exporting |
| `tools/soup.py` | Averages the weights of two checkpoints of the same model (run 1 and run 2) into one |
| `tools/merge_ensemble.py` | Puts several exported models into one ONNX file; predict.py runs each and fuses the boxes (WBF) |
| `tools/ensemble_search.py` | Scores models and their WBF ensembles on validation, predicting with each model once |
| `tools/make_submission.py` | Builds the zip (`predict.py` + model at the zip root), checks total size, runs a smoke test |
| `kaggle/01–06_*.ipynb` | Public data → pretraining → organizer data → fine-tune and package → re-export → TTA test |

## Reproduce (Kaggle)

1. `01_data_prep`: CPU notebook. Builds the public dataset.
2. `02_pretrain` (optional): T4. Adds vehicle pseudo-labels and pretrains YOLO11n at 640 on public data only.
3. `03_org_data`: CPU notebook. Imports the organizer data (15% holdout) and the public replay.
   `03b_pack_upload` (CPU): packs a bigger organizer upload (e.g. the 170k subset) into one zip; a Kaggle dataset of
   many files copies at ~25 files/s, one zip extracts at ~330 files/s. Notebook 04 reads 03b's output directly.
4. `04_finetune`: T4 x2 (both GPUs; x1 also works). Run 1 (`ft960`): COCO YOLO11n, 960 px. Run 2 (`ft640`, the current default): continues from `ft960_best.pt` at 640 px.
   Then exports weights-only INT8, scores three sizes and three NMS IoU thresholds, and packages the best.
5. `05_reexport`: CPU notebook. Re-exports notebook 04's checkpoint as weights-only INT8 (800, 960 px) and FP16 weights (800),
   evaluates each and writes `submission_<variant>_<size>.zip` (full INT8 lost 7.5 mAP on ft960).
6. `06_tta`: CPU notebook. Scores flip TTA, Soft-NMS and inference sizes, and packages the best.
7. `07_demo_images`: CPU notebook. Draws the model's boxes next to the ground truth on sample validation images (for the demo).
8. `08_ensemble`: CPU notebook. Scores run 1 + run 2 ensembles (weighted box fusion) and weight averages, and packages the best.

Training, export and quantization use the scoring image's library versions (`requirements.txt`).
`tools/test_in_docker.sh submission.zip val/images --map` runs a submission inside `najafabadiah/wildfire-eval:1`
offline on 2 CPUs and reports latency and mAP.

Before uploading, also run the organizers' `check_submission.py` (from the starting kit) on the unzipped folder.

## Live demo

`tools/live_demo.py` runs the submission's ONNX model through `predict.py` (same settings the scorer uses) and
draws its boxes live. It needs only `pip install numpy opencv-python onnxruntime`, and runs on a laptop CPU:

```bash
python tools/live_demo.py --model model.onnx --source demo_images/   # folder slideshow; also a video file or 0 for webcam
```

Keys: right/space next, left previous, `f` flip TTA on/off, `+`/`-` score threshold, `s` save frame, `q` quit.
The window shows the image beside a panel with the inference time and every detection's score; `--size 1920x1080`
changes its size (default 1600x900).
Images copied into the folder while it runs are picked up on the next keypress.

## Datasets and licenses

- **Organizer training set:** provided by Bayes Studio.
- **D-Fire** (Gaia, solutions on demand): images from third-party sources stay under their providers' terms.
  Cite: de Venâncio et al., *Neural Computing and Applications*, 2022.
- **Pyro-SDIS** (Pyronear / SDIS, Hugging Face `pyronear/pyro-sdis`): Apache-2.0.
- **COCO 2017** (car, bus and truck in the final model; person in the first pretraining run): annotations are CC BY 4.0, images are under Flickr terms.
- **Pretrained weights:** Ultralytics YOLO11n (COCO) for initialization, YOLO11x (COCO) for pseudo-labels only. Ultralytics is AGPL-3.0.
