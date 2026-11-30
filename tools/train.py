"""Ultralytics training wrapper with the settings used for this project.

Stage 1 (public pretraining, 640px, time-boxed):
  python -m tools.train --data data/wfd/data.yaml --model yolo11n.pt --imgsz 640 --hours 8.5 --name pre640
Stage 2 (fine-tune on organizer data + replay, larger input):
  python -m tools.train --data data/org/data.yaml --model runs/pre640/weights/best.pt --imgsz 960 \
      --epochs 40 --lr0 0.002 --name ft960

--hours makes Ultralytics fit the LR schedule to a wall-clock budget (Kaggle sessions stop at 12h).
"""
from __future__ import annotations

import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hours", type=float, default=None, help="wall-clock budget; overrides --epochs")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--optimizer", default="auto")
    ap.add_argument("--close-mosaic", type=int, default=5)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="train")
    ap.add_argument("--resume", action="store_true", help="resume from <project>/<name>/weights/last.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=1.0, help="use a fraction of the train set (smoke tests)")
    a = ap.parse_args()

    from ultralytics import YOLO

    if a.resume:
        model = YOLO(f"{a.project}/{a.name}/weights/last.pt")
        model.train(resume=True)
        return

    model = YOLO(a.model)
    kw = dict(
        data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device, workers=a.workers,
        project=a.project, name=a.name, exist_ok=True, seed=a.seed, deterministic=False,
        optimizer=a.optimizer, cos_lr=True, close_mosaic=a.close_mosaic, patience=1000,
        amp=True, cache=False, plots=True, save_period=-1, fraction=a.fraction,
        # augmentation: smoke/fire colour matters, so keep hue jitter small; no vertical flips
        hsv_h=0.010, hsv_s=0.6, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5,
        fliplr=0.5, flipud=0.0, mosaic=1.0, mixup=0.05,
    )
    if a.hours:
        kw["time"] = a.hours
    if a.lr0 is not None:
        kw["lr0"] = a.lr0
    print(json.dumps(kw, indent=2))
    model.train(**kw)


if __name__ == "__main__":
    main()
