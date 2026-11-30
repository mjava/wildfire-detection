"""Add pseudo-labelled person boxes to images whose source dataset never labelled people.

Fire/smoke datasets (D-Fire, Pyro-SDIS, ...) contain people that are unlabelled; training on
them as-is teaches the detector that people are background. A large COCO model (inference only)
adds confident person boxes (class 2) to those label files.

  python -m tools.pseudo_label_person --root data/wfd --sources dfire,pyro --model yolo11x.pt
Writes a JSON report to <root>/sources/pseudo_person.json. Idempotent: images that already
have class-2 boxes are skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PERSON = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sources", required=True, help="comma list of filename prefixes to label")
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--min-px", type=float, default=8.0, help="ignore boxes smaller than this (pixels, both sides)")
    a = ap.parse_args()

    from ultralytics import YOLO

    root = Path(a.root)
    prefixes = tuple(f"{s}_" for s in a.sources.split(","))
    todo = []
    for split in ("train", "val"):
        for ip in sorted((root / "images" / split).glob("*.jpg")):
            if not ip.name.startswith(prefixes):
                continue
            lp = root / "labels" / split / (ip.stem + ".txt")
            txt = lp.read_text() if lp.exists() else ""
            if any(l.split()[0] == str(PERSON) for l in txt.splitlines() if l.strip()):
                continue
            todo.append((ip, lp))
    print(f"pseudo-labelling {len(todo)} images with {a.model}")
    model = YOLO(a.model)
    n_img, n_box = 0, 0
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        res = model.predict([str(p) for p, _ in chunk], imgsz=a.imgsz, conf=a.conf, classes=[0],
                            device=a.device, half=True, verbose=False)
        for (ip, lp), r in zip(chunk, res):
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            wh = b.xywh[:, 2:].cpu().numpy()
            keep = (wh >= a.min_px).all(1)
            xywhn = b.xywhn.cpu().numpy()[keep]
            if len(xywhn) == 0:
                continue
            with open(lp, "a") as f:
                for cx, cy, w, h in xywhn:
                    f.write(f"{PERSON} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            n_img += 1
            n_box += len(xywhn)
        if (i // a.batch) % 50 == 0:
            print(f"  {i}/{len(todo)}  images_with_people={n_img} boxes={n_box}")
    rep = {"model": a.model, "conf": a.conf, "images_scanned": len(todo), "images_with_people": n_img,
           "person_boxes_added": n_box, "sources": a.sources}
    (root / "sources").mkdir(exist_ok=True)
    (root / "sources" / "pseudo_person.json").write_text(json.dumps(rep, indent=2))
    for c in root.glob("labels/*.cache"):
        c.unlink()  # force Ultralytics to re-read the labels
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
