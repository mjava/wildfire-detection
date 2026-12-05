"""Import any YOLO-format folder (D-Fire, Roboflow exports, the organizer set if it is YOLO).

Finds every image under --src, pairs it with its label (sibling 'labels' dir or same dir),
maps classes to fire/smoke/vehicle and writes into the unified dataset.

Class mapping, in priority order:
  1. --class-map "0:smoke,1:fire"     (explicit; required if the folder has no names file)
  2. names from a data.yaml / classes.txt / _darknet.labels found under --src

Split: from the path (train / val / valid / test -> val), or forced with --split.

Example (D-Fire Kaggle mirror):
  python -m data_prep.prepare_yolo_folder --src /kaggle/input/smoke-fire-detection-yolo \
      --out data/wfd --prefix dfire
"""
from __future__ import annotations

import argparse
import re
import zlib
from collections import Counter
from pathlib import Path

from .common import IMG_EXTS, Writer, even_sample, load_rgb, map_name, parse_class_map, read_yolo_txt


def find_names(src: Path):
    import yaml  # pyyaml

    for p in sorted(src.rglob("*.yaml")) + sorted(src.rglob("*.yml")):
        try:
            d = yaml.safe_load(p.read_text())
        except Exception:
            continue
        if isinstance(d, dict) and "names" in d:
            n = d["names"]
            names = dict(enumerate(n)) if isinstance(n, list) else {int(k): v for k, v in n.items()}
            return names, p
    for fn in ("classes.txt", "_darknet.labels", "obj.names"):
        for p in src.rglob(fn):
            lines = [l.strip() for l in p.read_text().splitlines() if l.strip()]
            return dict(enumerate(lines)), p
    return None, None


def label_for(img: Path) -> Path | None:
    parts = list(img.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        cand = Path(*parts[:idx], "labels", *parts[idx + 1:]).with_suffix(".txt")
        if cand.exists():
            return cand
    cand = img.with_suffix(".txt")
    return cand if cand.exists() else None


def split_of(path: Path, root: Path) -> str:
    rel = [p.lower() for p in path.relative_to(root).parts[:-1]]
    if any(re.fullmatch(r"(val|valid|validation|test|testing)", p) for p in rel):
        return "val"
    return "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--class-map", default=None, help="e.g. '0:smoke,1:fire' or '0:fire,1:drop,2:smoke'")
    ap.add_argument("--split", default=None, choices=[None, "train", "val"])
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-val", type=int, default=None)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--allow-unlabeled", action="store_true",
                    help="treat images without a label file as negatives (default: skip them)")
    ap.add_argument("--val-frac", type=float, default=None,
                    help="ignore folder splits and hold out this fraction as val (deterministic hash split)")
    ap.add_argument("--gray-frac", type=float, default=0.0, help="share of train images stored as grayscale")
    a = ap.parse_args()

    src = Path(a.src)
    cmap = parse_class_map(a.class_map)
    if cmap is None:
        names, f = find_names(src)
        if names is None:
            raise SystemExit("No names file found: pass --class-map explicitly")
        cmap = {k: map_name(v) for k, v in names.items() if map_name(v) is not None}
        print(f"class names from {f}: {names} -> map {cmap}")
    else:
        print(f"explicit class map: {cmap}")

    imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)
    by_split = {"train": [], "val": []}
    for p in imgs:
        if a.val_frac is not None:
            key = str(p.relative_to(src).with_suffix(""))
            sp = "val" if (zlib.crc32(key.encode()) % 10000) < a.val_frac * 10000 else "train"
        else:
            sp = a.split or split_of(p, src)
        by_split[sp].append(p)
    by_split["train"] = even_sample(by_split["train"], a.max_train)
    by_split["val"] = even_sample(by_split["val"], a.max_val)
    print({k: len(v) for k, v in by_split.items()}, "images selected of", len(imgs))

    w = Writer(a.out, a.prefix, a.max_side, dedupe=not a.no_dedupe, gray_frac=a.gray_frac)
    src_counts, dropped, unlabeled, bad = Counter(), Counter(), 0, 0
    for split, paths in by_split.items():
        for i, p in enumerate(paths):
            lp = label_for(p)
            if lp is None and not a.allow_unlabeled:
                unlabeled += 1
                continue
            rows = read_yolo_txt(lp.read_text()) if lp else []
            out_rows = []
            for c, *box in rows:
                src_counts[c] += 1
                if c in cmap:
                    out_rows.append((cmap[c], *box))
                else:
                    dropped[c] += 1
            try:
                im = load_rgb(p)
            except Exception:
                bad += 1
                continue
            rel = [q for q in p.relative_to(src).with_suffix("").parts if q.lower() not in ("images", "labels")]
            w.write(split, "_".join(rel[-3:]), im, out_rows)  # path-derived name avoids collisions
            if i % 2000 == 0:
                print(f"  {split}: {i}/{len(paths)}")
    w.finish({"src_class_counts": dict(src_counts), "dropped_class_counts": dict(dropped),
              "skipped_unlabeled": unlabeled, "unreadable": bad, "class_map": cmap})


if __name__ == "__main__":
    main()
