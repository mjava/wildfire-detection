"""Shared helpers: one unified YOLO dataset with classes 0=fire, 1=smoke, 2=ground vehicle
(the organizer class ids).

Layout written by every importer (Ultralytics convention):
  <out>/images/{train,val}/<prefix>_<name>.jpg
  <out>/labels/{train,val}/<prefix>_<name>.txt
Images are EXIF-transposed, converted to RGB, resized so the long side <= max_side and
re-encoded as JPEG. Labels stay normalized, so resizing doesn't change them.
"""
from __future__ import annotations

import io
import json
import re
import zlib
from pathlib import Path

from PIL import Image, ImageOps

CLASS_NAMES = ["fire", "smoke", "vehicle"]
DISPLAY_NAMES = ["Fire", "Smoke", "Ground vehicle"]  # exact labels predict() must return
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Source class name -> our class id. Anything not listed is dropped (printed in the summary).
NAME_ALIASES = {
    "fire": 0, "flame": 0, "flames": 0, "fires": 0,
    "smoke": 1, "smokes": 1,
    # ground vehicles: cars, trucks, buses and similar
    "vehicle": 2, "vehicles": 2, "groundvehicle": 2, "car": 2, "cars": 2, "truck": 2, "trucks": 2,
    "bus": 2, "buses": 2, "van": 2, "pickup": 2, "suv": 2, "firetruck": 2, "lorry": 2,
}


def map_name(name: str):
    return NAME_ALIASES.get(re.sub(r"[^a-z]", "", str(name).lower()))


def parse_class_map(spec: str | None) -> dict[int, int] | None:
    """'0:smoke,1:fire' -> {0: 1, 1: 0}. Target may be a name or an id; 'drop' drops."""
    if not spec:
        return None
    out = {}
    for kv in spec.split(","):
        k, v = kv.split(":")
        if v.strip().lower() == "drop":
            continue
        out[int(k)] = int(v) if v.strip().isdigit() else map_name(v)
        if out[int(k)] is None:
            raise ValueError(f"unknown target class '{v}' in class map")
    return out


def load_rgb(src, exif: bool = True) -> Image.Image:
    im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    if exif:  # match cv2.imread's EXIF handling; off for sources whose boxes are in raw-pixel frame
        im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def resize_max(im: Image.Image, max_side: int) -> Image.Image:
    w, h = im.size
    s = max_side / max(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    return im


def dhash(im: Image.Image, size: int = 8) -> int:
    g = im.convert("L").resize((size + 1, size), Image.BILINEAR)
    px = list(g.getdata())
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | (px[r * (size + 1) + c] > px[r * (size + 1) + c + 1])
    return bits


def clean_boxes(rows, min_wh: float = 1e-3):
    """rows of (cls, cx, cy, w, h) normalized -> clipped to the image, tiny/degenerate dropped."""
    out = []
    for c, cx, cy, w, h in rows:
        x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        if x2 - x1 < min_wh or y2 - y1 < min_wh:
            continue
        out.append((int(c), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return out


def read_yolo_txt(text: str):
    rows = []
    for line in text.strip().splitlines():
        v = line.split()
        if len(v) >= 5:  # ignore segment polygons beyond the first 5 values only if it's a box line
            if len(v) > 5:  # polygon label -> bounding box
                xs, ys = list(map(float, v[1::2])), list(map(float, v[2::2]))
                x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                rows.append((int(float(v[0])), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
            else:
                rows.append((int(float(v[0])), *map(float, v[1:5])))
    return rows


class Writer:
    """Writes samples into the unified dataset and keeps per-source statistics."""

    def __init__(self, out: str, prefix: str, max_side: int = 640, quality: int = 92, dedupe: bool = True,
                 gray_frac: float = 0.0):
        self.out, self.prefix, self.max_side, self.quality = Path(out), prefix, max_side, quality
        self.gray_frac = gray_frac  # share of *train* images stored as grayscale (test set has thermal/gray images)
        self.dedupe, self.hashes = dedupe, set()
        self.stats = {"written": {"train": 0, "val": 0}, "duplicates": 0, "empty_images": 0,
                      "boxes": {n: 0 for n in CLASS_NAMES}}
        for s in ("train", "val"):
            (self.out / "images" / s).mkdir(parents=True, exist_ok=True)
            (self.out / "labels" / s).mkdir(parents=True, exist_ok=True)

    def encode(self, split: str, name: str, im: Image.Image):
        """Stateless part (safe in worker processes): resize, optional grayscale, hash, JPEG-encode."""
        im = resize_max(im, self.max_side)
        h = dhash(im) if self.dedupe else None
        stem = f"{self.prefix}_{re.sub(r'[^A-Za-z0-9_-]', '_', name)}"
        gray = split == "train" and self.gray_frac and (zlib.crc32(stem.encode()) % 1000) < self.gray_frac * 1000
        if gray:
            im = im.convert("L").convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=self.quality)
        return stem, buf.getvalue(), h, bool(gray)

    def write_encoded(self, split: str, stem: str, data: bytes, h, gray: bool, rows) -> bool:
        if h is not None:
            if h in self.hashes:
                self.stats["duplicates"] += 1
                return False
            self.hashes.add(h)
        (self.out / "images" / split / f"{stem}.jpg").write_bytes(data)
        rows = clean_boxes(rows)
        (self.out / "labels" / split / f"{stem}.txt").write_text(
            "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {bh:.6f}\n" for c, cx, cy, w, bh in rows))
        self.stats["written"][split] += 1
        self.stats["empty_images"] += not rows
        self.stats["grayscale"] = self.stats.get("grayscale", 0) + gray
        for r in rows:
            self.stats["boxes"][CLASS_NAMES[r[0]]] += 1
        return True

    def write(self, split: str, name: str, im: Image.Image, rows) -> bool:
        return self.write_encoded(split, *self.encode(split, name, im), rows)

    def finish(self, extra: dict | None = None):
        rep = {"source": self.prefix, **self.stats, **(extra or {})}
        (self.out / "sources").mkdir(exist_ok=True)
        (self.out / "sources" / f"{self.prefix}.json").write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=2))
        return rep


def even_sample(items: list, n: int | None) -> list:
    """Deterministic, evenly spaced subsample -- spreads over cameras/videos when items are sorted."""
    if n is None or n >= len(items):
        return items
    if n <= 0:
        return []
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]
