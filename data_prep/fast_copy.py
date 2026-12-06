"""Copy a directory tree with many threads.

Kaggle input mounts have high per-file latency, so copying ~100k small files one by one takes
an hour; with 64 parallel threads it takes minutes.

  python -m data_prep.fast_copy SRC DST [--threads 64] [--only images,labels,sources]
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor


def fast_copy(src: str, dst: str, threads: int = 64, only: list[str] | None = None) -> int:
    pairs = []
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        if only and rel != "." and rel.split(os.sep)[0] not in only:
            continue
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        pairs += [(os.path.join(root, f), os.path.join(dst, rel, f)) for f in files]
    t0, n = time.time(), len(pairs)
    with ThreadPoolExecutor(threads) as ex:
        for i, _ in enumerate(ex.map(lambda p: shutil.copyfile(*p), pairs), 1):
            if i % 10000 == 0 or i == n:
                print(f"  copied {i}/{n} files ({i / (time.time() - t0):.0f} files/s)", flush=True)
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--only", default=None, help="comma list of top-level folders to copy")
    a = ap.parse_args()
    fast_copy(a.src, a.dst, a.threads, a.only.split(",") if a.only else None)
