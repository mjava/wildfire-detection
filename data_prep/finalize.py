"""Write data.yaml for the unified dataset and print per-source / per-class statistics.

  python -m data_prep.finalize --root data/wfd
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .common import CLASS_NAMES


def stats(root: Path) -> dict:
    out = {}
    for split in ("train", "val"):
        per_src = defaultdict(Counter)
        for lp in (root / "labels" / split).glob("*.txt"):
            src = lp.name.split("_", 1)[0]
            per_src[src]["images"] += 1
            lines = [l for l in lp.read_text().splitlines() if l.strip()]
            if not lines:
                per_src[src]["empty"] += 1
            for l in lines:
                per_src[src][CLASS_NAMES[int(l.split()[0])]] += 1
        out[split] = {s: dict(c) for s, c in sorted(per_src.items())}
        tot = Counter()
        for c in per_src.values():
            tot.update(c)
        out[split]["TOTAL"] = dict(tot)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES)))
    s = stats(root)
    (root / "stats.json").write_text(json.dumps(s, indent=2))
    print((root / "data.yaml").read_text())
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
