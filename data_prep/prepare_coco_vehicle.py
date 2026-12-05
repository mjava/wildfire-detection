"""Import COCO 2017 ground-vehicle boxes (car, bus, truck; CC BY 4.0 annotations) as class 2.

Only images with >=1 non-crowd vehicle and *no* crowd vehicle region are used (crowd regions can't
be expressed in YOLO labels and would otherwise teach the model that parked rows are background).
Other COCO categories are ignored -- they are not our classes.

Either point --coco-root at a local COCO (with annotations/ and train2017/ val2017/) or let the
script download the annotation zip (~250 MB) and only the selected images.

  python -m data_prep.prepare_coco_vehicle --out data/wfd --n-train 8000 --n-val 800
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import Writer, even_sample, load_rgb

VEHICLE = 2
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def fetch(url: str, retries: int = 4) -> bytes:
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(2 ** k)


def load_annotations(coco_root: Path | None, cache: Path, split: str) -> dict:
    name = f"instances_{split}2017.json"
    if coco_root:
        hits = list(coco_root.rglob(name))
        if hits:
            return json.loads(hits[0].read_text())
    cache.mkdir(parents=True, exist_ok=True)
    z = cache / "annotations_trainval2017.zip"
    if not z.exists():
        print("downloading COCO annotations ...")
        z.write_bytes(fetch(ANN_URL))
    with zipfile.ZipFile(z) as zf:
        return json.loads(zf.read(f"annotations/{name}"))


def select(d: dict, n: int, min_area_px: float, categories: list[str]):
    cids = {c["id"] for c in d["categories"] if c["name"] in categories}
    imgs = {im["id"]: im for im in d["images"]}
    per, crowd = {}, set()
    for a in d["annotations"]:
        if a["category_id"] not in cids:
            continue
        if a.get("iscrowd"):
            crowd.add(a["image_id"])
        elif a["area"] >= min_area_px:
            per.setdefault(a["image_id"], []).append(a["bbox"])
    ids = sorted(i for i in per if i not in crowd)
    ids = even_sample(ids, n)
    return [(imgs[i], per[i]) for i in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--coco-root", default=None)
    ap.add_argument("--cache", default="/tmp/coco_cache")
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-val", type=int, default=800)
    ap.add_argument("--categories", default="car,bus,truck", help="COCO category names mapped to ground vehicle")
    ap.add_argument("--min-area", type=float, default=0.0, help="drop vehicle boxes smaller than this (px^2)")
    ap.add_argument("--gray-frac", type=float, default=0.0)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()

    root = Path(a.coco_root) if a.coco_root else None
    w = Writer(a.out, "cocoveh", a.max_side, gray_frac=a.gray_frac)
    cats = a.categories.split(",")
    failed = 0
    for split, coco_split, n in (("train", "train", a.n_train), ("val", "val", a.n_val)):
        d = load_annotations(root, Path(a.cache), coco_split)
        items = select(d, n, a.min_area, cats)
        del d
        print(f"{split}: {len(items)} COCO images with {cats}")

        img_dir = None
        if root:
            dirs = [p for p in root.rglob(f"{coco_split}2017") if p.is_dir()]
            img_dir = dirs[0] if dirs else None

        def get(item):
            im, boxes = item
            local = img_dir / im["file_name"] if img_dir else None
            local = local if local and local.exists() else None
            data = local.read_bytes() if local else fetch(im["coco_url"])
            return im, boxes, data

        with ThreadPoolExecutor(a.threads) as ex:
            futs = [ex.submit(get, it) for it in items]
            for k, f in enumerate(futs):
                try:
                    im, boxes, data = f.result()
                except Exception as e:
                    failed += 1
                    print("failed:", e)
                    continue
                W, H = im["width"], im["height"]
                rows = [(VEHICLE, (x + bw / 2) / W, (y + bh / 2) / H, bw / W, bh / H) for x, y, bw, bh in boxes]
                w.write(split, Path(im["file_name"]).stem, load_rgb(data, exif=False), rows)  # COCO boxes use raw pixel frame
                if k % 2000 == 0:
                    print(f"  {split}: {k}/{len(items)}")
    w.finish({"failed_downloads": failed})


if __name__ == "__main__":
    main()
