# wildfire-detection

Fire / Smoke / Person object detector for the Bayes Studio hackathon. The goal is the highest
COCO mAP@0.50:0.95 from a model file **strictly under 6 MB** with **INT8 parameters**.

**Approach:**
- **Model:** YOLO11n, starting from COCO-pretrained weights.
- **Pretraining data:** curated public data (D-Fire, Pyro-SDIS, COCO persons), with person boxes
  added by a large COCO model to fire/smoke images that never labelled people.
- **Fine-tuning:** on the organizer data at a higher input size.
- **Quantization:** ONNX Runtime static quantization. Weights are per-channel INT8, activations INT8, biases INT32.
- **Post-processing:** decoding, NMS and optional flip-TTA run in float in `infer.py`. These steps have no learned parameters.

See [PLAN.md](PLAN.md) for the strategy and [EXPERIMENTS.md](EXPERIMENTS.md) for results.

## Layout

| Path | What it does |
|---|---|
| `infer.py` | Submission inference script: RGB images → `{label, bbox [x_min,y_min,x_max,y_max], score}` |
| `wfd/` | Runtime: ONNX Runtime detector, letterbox, decoding, NMS, TTA/WBF |
| `data_prep/` | Import D-Fire / any YOLO folder, Pyro-SDIS, COCO persons into one dataset (0 fire, 1 smoke, 2 person) |
| `tools/pseudo_label_person.py` | Add person boxes to fire/smoke images using a large COCO model |
| `tools/train.py` | Ultralytics training wrapper (time-boxed) |
| `tools/export_int8.py` | `.pt` → FP32 ONNX (raw head outputs) → INT8 QDQ ONNX; checks size < 6,000,000 bytes and that every weight is INT8 |
| `tools/evaluate.py` | pycocotools mAP@0.50:0.95 of the ONNX file itself, per class |
| `kaggle/01_data_prep.ipynb` | Builds the public dataset on a Kaggle CPU notebook |
| `kaggle/02_pretrain.ipynb` | Pseudo-labels people, pretrains on a T4, exports INT8, evaluates |

## Inference

```bash
pip install -r requirements-infer.txt
python infer.py --model model_int8.onnx --source images/ --out detections.json
```

```python
from infer import load_model
det = load_model("model_int8.onnx")
dets = det(rgb_uint8_image)  # [{"label": "Smoke", "bbox": [x1, y1, x2, y2], "score": 0.91}, ...]
```

## Reproduce

1. **Build the dataset:** run `kaggle/01_data_prep.ipynb` on a Kaggle notebook with no GPU and Internet on,
   with the D-Fire mirror `sayedgamal99/smoke-fire-detection-yolo` added as input.
2. **Pretrain:** run `kaggle/02_pretrain.ipynb` on a T4 with notebook 01's output as input.
3. **Run locally instead:**
   ```bash
   pip install -r requirements.txt
   python -m data_prep.prepare_yolo_folder --src <dfire> --out data/wfd --prefix dfire
   python -m data_prep.prepare_pyro_sdis --out data/wfd
   python -m data_prep.prepare_coco_person --out data/wfd
   python -m data_prep.finalize --root data/wfd
   python -m tools.pseudo_label_person --root data/wfd --sources dfire,pyro
   python -m tools.train --data data/wfd/data.yaml --model yolo11n.pt --imgsz 640 --hours 8.5 --name pre640
   python -m tools.export_int8 --weights runs/pre640/weights/best.pt --calib-dir data/wfd/images/train --out model_int8.onnx
   python -m tools.evaluate --model model_int8.onnx --images data/wfd/images/val
   ```

## Datasets and licenses

- **D-Fire** (Gaia, solutions on demand): images from third-party sources stay under their providers' terms.
  Cite: de Venâncio et al., *Neural Computing and Applications*, 2022.
- **Pyro-SDIS** (Pyronear / SDIS): Apache-2.0.
- **COCO 2017:** annotations are CC BY 4.0. Images are under Flickr terms.
- **Ultralytics:** AGPL-3.0.
