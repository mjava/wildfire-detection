"""Pick a source-balanced subset of a converted dataset (for upload / training).

The hidden test set is "drawn evenly from many sources", while the organizer training data is
dominated by a few large sources. This caps every source at the same number of images
("water-filling": small sources are taken whole, large ones are trimmed evenly) so the subset --
and especially the validation split -- looks more like the test set.

Source = the part of the original filename before the first "__", e.g.
  org_train_visionnest__train__abc.jpg -> "visionnest"

  python -m data_prep.balanced_subset --src C:\\wfd_org --out C:\\wfd_org_sub --train 100000 --val 6000
Files are hard-linked when possible (instant, no extra disk), otherwise copied.

  --max-side-train 704: re-encode only the TRAIN images at <= 704 px on the long side (for 640 px training:
  ~half the bytes, faster JPEG decoding on Kaggle's 4 CPUs). Validation images are always kept as they are,
  so scores stay comparable. The selection is deterministic: the same --val gives the same validation set.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .common import CLASS_NAMES, even_sample


def source_of(stem: str) -> str:
    rest = stem.split("_", 2)[2] if stem.count("_") >= 2 else stem  # drop "<prefix>_<split>_"
    return rest.split("__")[0] if "__" in rest else re.split(r"[_\-]", rest)[0]


def water_fill(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Largest per-source cap c with sum(min(n, c)) <= total."""
    if sum(sizes.values()) <= total:
        return dict(sizes)
    lo, hi = 0, max(sizes.values())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if sum(min(n, mid) for n in sizes.values()) <= total else (lo, mid - 1)
    take = {s: min(n, lo) for s, n in sizes.items()}
    spare = total - sum(take.values())  # hand out the remainder to the sources that were capped
    for s in sorted((s for s, n in sizes.items() if n > lo), key=lambda s: -sizes[s])[:spare]:
        take[s] += 1
    return take


def link_or_copy(a: Path, b: Path):
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


def resize_copy(args):
    """Re-encode one image at <= max_side px (keeps its mode, e.g. grayscale); link it if already small."""
    from PIL import Image
    from .common import resize_max
    src, dst, max_side, quality = args
    with Image.open(src) as im:
        if max(im.size) <= max_side:
            link_or_copy(Path(src), Path(dst))
            return
        im = resize_max(im.convert("L") if im.mode == "L" else im.convert("RGB"), max_side)
        im.save(dst, format="JPEG", quality=quality)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="converted dataset (images/ labels/ sources/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=100000)
    ap.add_argument("--val", type=int, default=6000)
    ap.add_argument("--max-side-train", type=int, default=None, help="re-encode train images at <= this size")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    report = {"src": str(src), "max_side_train": a.max_side_train}
    for split, total in (("train", a.train), ("val", a.val)):
        by_src = defaultdict(list)
        for ip in sorted((src / "images" / split).glob("*.jpg")):
            by_src[source_of(ip.stem)].append(ip)
        take = water_fill({s: len(v) for s, v in by_src.items()}, total)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        boxes, empty, n = Counter(), 0, 0
        resize = a.max_side_train if split == "train" else None
        jobs = []
        for s, paths in by_src.items():
            for ip in even_sample(paths, take[s]):  # spread over each source's videos / scenes
                lp = src / "labels" / split / (ip.stem + ".txt")
                if resize:
                    jobs.append((str(ip), str(out / "images" / split / ip.name), resize, a.quality))
                else:
                    link_or_copy(ip, out / "images" / split / ip.name)
                lines = [l for l in (lp.read_text().splitlines() if lp.exists() else []) if l.strip()]
                (out / "labels" / split / lp.name).write_text("".join(l + "\n" for l in lines))
                empty += not lines
                for l in lines:
                    boxes[CLASS_NAMES[int(l.split()[0])]] += 1
                n += 1
        if jobs:
            print(f"{split}: re-encoding {len(jobs)} images at <= {resize} px with {a.workers} workers ...", flush=True)
            with ProcessPoolExecutor(a.workers) as ex:
                for i, _ in enumerate(ex.map(resize_copy, jobs, chunksize=64), 1):
                    if i % 10000 == 0:
                        print(f"  {i}/{len(jobs)}", flush=True)
        report[split] = {"images": n, "empty": empty, "boxes": dict(boxes),
                         "per_source": {s: [take[s], len(v)] for s, v in sorted(by_src.items(), key=lambda kv: -len(kv[1]))}}
        print(f"{split}: {n} images from {len(by_src)} sources, cap per source = {max(take.values()) if take else 0}")
        print("  boxes:", dict(boxes), " empty images:", empty)
    (out / "sources").mkdir(exist_ok=True)
    orig = src / "sources" / "org.json"
    org = json.loads(orig.read_text()) if orig.exists() else {"source": "org"}
    org["full_dataset"] = {k: org.get(k) for k in ("written", "boxes")}
    org["written"] = {"train": report["train"]["images"], "val": report["val"]["images"]}
    org["boxes"] = {k: report["train"]["boxes"].get(k, 0) + report["val"]["boxes"].get(k, 0) for k in CLASS_NAMES}
    org["balanced_subset"] = report
    (out / "sources" / "org.json").write_text(json.dumps(org, indent=2))
    print(f"wrote {out} (per-source table in sources/org.json)")


if __name__ == "__main__":
    main()
