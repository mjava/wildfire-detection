"""Import any YOLO-format dataset (organizer data, D-Fire, Roboflow exports) -- a folder or a .zip.

Reads a .zip directly (no extraction needed), pairs every image with its label (sibling 'labels'
dir or same dir), maps classes to fire/smoke/vehicle and writes into the unified dataset.
Decoding/resizing runs in parallel worker processes (--workers).

Class mapping, in priority order:
  1. --class-map "0:fire,1:smoke,2:vehicle"   (unlisted ids are dropped)
  2. names from a data.yaml / classes.txt / _darknet.labels inside --src

Split: from the path (train / val / valid / test -> val), --split to force one, or --val-frac for a
deterministic hash split that ignores the folders.

Examples:
  # organizer zip on a laptop -> small 1024-px dataset to upload
  python -m data_prep.prepare_yolo_folder --src train_val.zip --out wfd_org --prefix org \
      --class-map 0:fire,1:smoke,2:vehicle --allow-unlabeled --max-side 1024
  # D-Fire Kaggle mirror
  python -m data_prep.prepare_yolo_folder --src /kaggle/input/smoke-fire-detection-yolo --out data/wfd --prefix dfire
"""
from __future__ import annotations

import argparse
import io
import os
import re
import time
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

from .common import IMG_EXTS, Writer, even_sample, load_rgb, map_name, parse_class_map, read_yolo_txt

_SRC = None  # per-process source handle


class Source:
    """Uniform read access to a directory or a zip file, using POSIX-style relative names."""

    def __init__(self, path: str):
        self.path = path
        self.is_zip = str(path).lower().endswith(".zip")
        if self.is_zip:
            self.zf = zipfile.ZipFile(path)
            self.names = [n for n in self.zf.namelist() if not n.endswith("/") and "__MACOSX" not in n]
        else:
            root = Path(path)
            self.names = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]

    def read(self, name: str) -> bytes:
        return self.zf.read(name) if self.is_zip else (Path(self.path) / name).read_bytes()


def find_names(src: Source):
    import yaml  # pyyaml

    for n in sorted(x for x in src.names if x.lower().endswith((".yaml", ".yml"))):
        try:
            d = yaml.safe_load(src.read(n).decode("utf-8", "replace"))
        except Exception:
            continue
        if isinstance(d, dict) and "names" in d:
            v = d["names"]
            return (dict(enumerate(v)) if isinstance(v, list) else {int(k): x for k, x in v.items()}), n
    for n in src.names:
        if PurePosixPath(n).name in ("classes.txt", "_darknet.labels", "obj.names"):
            lines = [l.strip() for l in src.read(n).decode().splitlines() if l.strip()]
            return dict(enumerate(lines)), n
    return None, None


def label_for(img: str, names: set[str]) -> str | None:
    p = PurePosixPath(img)
    parts = list(p.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        cand = str(PurePosixPath(*parts[:idx], "labels", *parts[idx + 1:]).with_suffix(".txt"))
        if cand in names:
            return cand
    cand = str(p.with_suffix(".txt"))
    return cand if cand in names else None


def split_of(name: str) -> str:
    parts = [q.lower() for q in PurePosixPath(name).parts[:-1]]
    return "val" if any(re.fullmatch(r"(val|valid|validation|test|testing)", q) for q in parts) else "train"


def out_name(name: str) -> str:
    rel = [q for q in PurePosixPath(name).with_suffix("").parts if q.lower() not in ("images", "labels")]
    return "_".join(rel[-3:])  # path-derived name avoids collisions between folders


def _init(path):
    global _SRC
    _SRC = Source(path)


def _work(task):
    """Runs in a worker: read label + image, map classes, resize/encode. Returns everything to write."""
    split, img, lbl, cmap, wcfg = task
    rows, src_c, drop_c = [], Counter(), Counter()
    if lbl:
        for c, *box in read_yolo_txt(_SRC.read(lbl).decode("utf-8", "replace")):
            src_c[c] += 1
            if c in cmap:
                rows.append((cmap[c], *box))
            else:
                drop_c[c] += 1
    try:
        im = load_rgb(io.BytesIO(_SRC.read(img)))
    except Exception:
        return None
    w = Writer.__new__(Writer)
    w.prefix, w.max_side, w.quality, w.gray_frac, w.dedupe = wcfg
    return split, w.encode(split, out_name(img), im), rows, src_c, drop_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dataset folder or .zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--class-map", default=None, help="e.g. '0:smoke,1:fire' or '0:fire,1:drop,2:smoke'")
    ap.add_argument("--split", default=None, choices=[None, "train", "val"])
    ap.add_argument("--val-frac", type=float, default=None,
                    help="ignore folder splits and hold out this fraction as val (deterministic hash split)")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-val", type=int, default=None)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--gray-frac", type=float, default=0.0, help="share of train images stored as grayscale")
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--allow-unlabeled", action="store_true",
                    help="treat images without a label file as negatives (default: skip them)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    src = Source(a.src)
    cmap = parse_class_map(a.class_map)
    if cmap is None:
        names, f = find_names(src)
        if names is None:
            raise SystemExit("No names file found: pass --class-map explicitly")
        cmap = {k: map_name(v) for k, v in names.items() if map_name(v) is not None}
        print(f"class names from {f}: {names} -> map {cmap}")
    else:
        print(f"explicit class map: {cmap}")

    name_set = set(src.names)
    imgs = sorted(n for n in src.names if PurePosixPath(n).suffix.lower() in IMG_EXTS)
    by_split = {"train": [], "val": []}
    for n in imgs:
        if a.val_frac is not None:
            key = str(PurePosixPath(n).with_suffix("")).encode()
            sp = "val" if (zlib.crc32(key) % 10000) < a.val_frac * 10000 else "train"
        else:
            sp = a.split or split_of(n)
        by_split[sp].append(n)
    by_split["train"] = even_sample(by_split["train"], a.max_train)
    by_split["val"] = even_sample(by_split["val"], a.max_val)
    print({k: len(v) for k, v in by_split.items()}, "images selected of", len(imgs), flush=True)

    w = Writer(a.out, a.prefix, a.max_side, quality=a.quality, dedupe=not a.no_dedupe, gray_frac=a.gray_frac)
    wcfg = (w.prefix, w.max_side, w.quality, w.gray_frac, w.dedupe)
    tasks, unlabeled = [], 0
    for split, names in by_split.items():
        for n in names:
            lbl = label_for(n, name_set)
            if lbl is None and not a.allow_unlabeled:
                unlabeled += 1
                continue
            tasks.append((split, n, lbl, cmap, wcfg))
    if src.is_zip:
        src.zf.close()

    src_counts, dropped, bad, t0 = Counter(), Counter(), 0, time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.src,)) as ex:
        for i, r in enumerate(ex.map(_work, tasks, chunksize=16), 1):
            if r is None:
                bad += 1
                continue
            split, enc, rows, sc, dc = r
            src_counts.update(sc)
            dropped.update(dc)
            w.write_encoded(split, *enc, rows)
            if i % 1000 == 0 or i == len(tasks):
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(tasks)}  {rate:.1f} img/s  ~{(len(tasks) - i) / rate / 60:.0f} min left", flush=True)
    w.finish({"src_class_counts": dict(sorted(src_counts.items())), "dropped_class_counts": dict(dropped),
              "skipped_unlabeled": unlabeled, "unreadable": bad, "class_map": cmap, "src": str(a.src)})


if __name__ == "__main__":
    main()
