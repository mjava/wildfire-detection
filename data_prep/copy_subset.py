"""Copy a subset of an existing unified dataset into another one (used to replay public data).

  python -m data_prep.copy_subset --src wfd640 --out wfd_v2 --prefixes dfire,pyro --max-train 15000 \
      --drop-classes 2 --no-val
Evenly subsamples per prefix, optionally removes label lines of some classes (e.g. the old class 2)
and can convert a share of the copied train images to grayscale.
"""
from __future__ import annotations

import argparse
import json
import shutil
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from .common import even_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefixes", required=True, help="comma list, e.g. dfire,pyro")
    ap.add_argument("--max-train", type=int, default=None, help="per prefix")
    ap.add_argument("--max-val", type=int, default=None, help="per prefix")
    ap.add_argument("--no-val", action="store_true", help="copy train only (keep val = organizer data)")
    ap.add_argument("--drop-classes", default="", help="comma list of class ids to strip from labels")
    ap.add_argument("--gray-frac", type=float, default=0.0)
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    drop = {c for c in a.drop_classes.split(",") if c}
    rep = {}
    for split in (["train"] if a.no_val else ["train", "val"]):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for pre in a.prefixes.split(","):
            imgs = sorted((src / "images" / split).glob(f"{pre}_*.jpg"))
            imgs = even_sample(imgs, a.max_train if split == "train" else a.max_val)
            def one(ip, split=split):
                lp = src / "labels" / split / (ip.stem + ".txt")
                lines = lp.read_text().splitlines() if lp.exists() else []
                lines = [l for l in lines if l.strip() and l.split()[0] not in drop]
                (out / "labels" / split / lp.name).write_text("".join(l + "\n" for l in lines))
                dst = out / "images" / split / ip.name
                if split == "train" and a.gray_frac and (zlib.crc32(ip.stem.encode()) % 1000) < a.gray_frac * 1000:
                    Image.open(ip).convert("L").convert("RGB").save(dst, quality=92)
                    return 1
                shutil.copyfile(ip, dst)
                return 0

            with ThreadPoolExecutor(32) as ex:  # input mounts are latency-bound: read in parallel
                n_gray = sum(ex.map(one, imgs))
            rep[f"{split}/{pre}"] = {"images": len(imgs), "grayscale": n_gray}
    (out / "sources").mkdir(exist_ok=True)
    (out / "sources" / "replay.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
