"""Import Pyro-SDIS (Hugging Face, Apache-2.0) -- wildfire smoke from fixed cameras in France.

Downloads the parquet shards with huggingface_hub (needs internet), subsamples evenly by image
name (spreads across cameras / days, avoids near-identical consecutive frames) and writes
smoke boxes as class 1.

  python -m data_prep.prepare_pyro_sdis --out data/wfd --n-train 12000 --n-val 1500
  # curated labels: --repo copelandlaris/pyro-sdis-FINAL
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import Writer, even_sample, load_rgb, read_yolo_txt

SMOKE = 1


def detect_columns(schema_names, first_row: dict):
    img_col = next((c for c in schema_names if isinstance(first_row[c], dict) and "bytes" in first_row[c]), None)
    ann_col = next((c for c in schema_names if "annot" in c.lower() or "label" in c.lower()), None)
    name_col = next((c for c in schema_names if c.lower() in ("image_name", "file_name", "filename", "name")), None)
    if img_col is None or ann_col is None:
        raise SystemExit(f"Could not identify image/annotation columns in {schema_names}")
    return img_col, ann_col, name_col


def parse_ann(v):
    if v is None:
        return []
    if isinstance(v, str):
        return read_yolo_txt(v)
    if isinstance(v, (list, tuple)):  # list of strings or of [cls, cx, cy, w, h]
        rows = []
        for e in v:
            rows += read_yolo_txt(e) if isinstance(e, str) else [(int(e[0]), *map(float, e[1:5]))]
        return rows
    raise ValueError(f"unknown annotation type {type(v)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default="pyronear/pyro-sdis")
    ap.add_argument("--local-dir", default=None, help="already-downloaded snapshot (skips download)")
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=1500)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--prefix", default="pyro")
    ap.add_argument("--gray-frac", type=float, default=0.0)
    a = ap.parse_args()

    import pyarrow.parquet as pq

    root = Path(a.local_dir) if a.local_dir else None
    if root is None:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(a.repo, repo_type="dataset", allow_patterns=["*.parquet", "*.md", "*.yaml"]))
    shards = sorted(root.rglob("*.parquet"))
    if not shards:
        raise SystemExit(f"No parquet files under {root}. If the repo ships image folders, use prepare_yolo_folder.")
    by_split = {"train": [], "val": []}
    for s in shards:
        by_split["val" if any(k in s.name.lower() for k in ("val", "test")) else "train"].append(s)
    print({k: [s.name for s in v] for k, v in by_split.items()})

    w = Writer(a.out, a.prefix, a.max_side, gray_frac=a.gray_frac)
    cols = None
    for split, files in by_split.items():
        # pass 1: names only, to choose an even subsample
        keys = []
        for f in files:
            pf = pq.ParquetFile(f)
            if cols is None:
                first = pf.read_row_group(0).slice(0, 1).to_pylist()[0]
                cols = detect_columns(pf.schema_arrow.names, first)
                print("columns: image=%s annotations=%s name=%s" % cols)
            name_col = cols[2]
            if name_col:
                names = pf.read(columns=[name_col]).column(0).to_pylist()
            else:
                names = [f"{f.stem}_{i:06d}" for i in range(pf.metadata.num_rows)]
            keys += [(n, str(f), i) for i, n in enumerate(names)]
        keys.sort()
        chosen = even_sample(keys, a.n_train if split == "train" else a.n_val)
        want = {}
        for n, f, i in chosen:
            want.setdefault(f, {})[i] = n
        print(f"{split}: {len(chosen)} of {len(keys)} rows selected")
        # pass 2: stream row groups, write selected rows
        done = 0
        for f, idx in want.items():
            pf = pq.ParquetFile(f)
            offset = 0
            for rg in range(pf.num_row_groups):
                n_rows = pf.metadata.row_group(rg).num_rows
                hit = [i for i in range(offset, offset + n_rows) if i in idx]
                if hit:
                    t = pf.read_row_group(rg, columns=[cols[0], cols[1]]).to_pylist()
                    for i in hit:
                        row = t[i - offset]
                        rows = [(SMOKE, *r[1:]) for r in parse_ann(row[cols[1]])]
                        w.write(split, Path(str(idx[i])).stem, load_rgb(row[cols[0]]["bytes"]), rows)
                        done += 1
                        if done % 2000 == 0:
                            print(f"  {split}: {done}/{len(chosen)}")
                offset += n_rows
    w.finish({"repo": a.repo})


if __name__ == "__main__":
    main()
