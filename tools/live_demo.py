"""Live demo: run the submitted ONNX model on images, a video or a webcam and draw its boxes.

Uses predict.py unchanged, so what you see is exactly what the scorer runs (same weights,
image size, flip TTA and NMS). Needs only numpy, opencv-python and onnxruntime; CPU is enough.

  pip install numpy opencv-python onnxruntime
  python tools/live_demo.py --model model.onnx --source demo_images/   # slideshow
  python tools/live_demo.py --model model.onnx --source clip.mp4       # video file
  python tools/live_demo.py --model model.onnx --source 0              # webcam 0

Keys:  right / space / n = next image   left / p = previous   f = flip TTA on/off
       + / - = score threshold up/down  s = save the current frame    q / Esc = quit
Images dropped into the folder while the demo runs are picked up on the next keypress.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import load_model, predict  # noqa: E402

COLORS = {"Fire": (30, 83, 201), "Smoke": (168, 111, 47), "Ground vehicle": (91, 143, 47)}  # BGR
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WIN = "Wildfire detection (live)"


def draw(img_bgr, dets, thr, ms, tta, name=""):
    out = img_bgr.copy()
    h, w = out.shape[:2]
    s = max(w, h) / 1280  # line and text scale relative to a 1280 px image
    lw, fs = max(2, round(3 * s)), max(0.5, 0.8 * s)
    shown = [d for d in dets if d["score"] >= thr]
    for d in sorted(shown, key=lambda d: d["score"]):
        x1, y1, x2, y2 = (int(round(v)) for v in d["box"])
        c = COLORS.get(d["label"], (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), c, lw)
        text = f'{d["label"]} {d["score"]:.2f}'
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, lw - 1))
        ty = y1 - 4 if y1 - th - bl - 4 > 0 else y1 + th + bl + 4
        cv2.rectangle(out, (x1, ty - th - bl), (x1 + tw + 6, ty + bl // 2), c, -1)
        cv2.putText(out, text, (x1 + 3, ty - bl // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                    max(1, lw - 1), cv2.LINE_AA)
    counts = {k: sum(d["label"] == k for d in shown) for k in COLORS}
    bar = (f'{ms:.0f} ms  |  flip TTA {"on" if tta else "off"}  |  score >= {thr:.2f}  |  '
           + "  ".join(f"{k}: {v}" for k, v in counts.items()) + (f"  |  {name}" if name else ""))
    bh = int(36 * max(s, 0.6))
    cv2.rectangle(out, (0, 0), (w, bh), (20, 32, 43), -1)
    cv2.putText(out, bar, (10, int(bh * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * max(s, 0.6), (240, 240, 240),
                1, cv2.LINE_AA)
    return out


def fit(img, max_w=1600, max_h=900):
    h, w = img.shape[:2]
    r = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, (int(w * r), int(h * r))) if r < 1 else img


def run_once(model, img_bgr):
    t = time.perf_counter()
    dets = predict(model, cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    return dets, (time.perf_counter() - t) * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the submission ONNX file")
    ap.add_argument("--source", required=True, help="image, folder of images, video file, or webcam index")
    ap.add_argument("--thr", type=float, default=0.30, help="only draw boxes at or above this score")
    ap.add_argument("--threads", type=int, default=0, help="ONNX Runtime threads (0 = all cores)")
    ap.add_argument("--save-dir", default="demo/live", help="where 's' saves frames")
    ap.add_argument("--no-window", action="store_true", help="no display: save every annotated image instead")
    a = ap.parse_args()

    import predict as P
    P.THREADS = a.threads or (__import__("os").cpu_count() or 2)  # a laptop is not pinned to 2 cores
    model = load_model(a.model)
    tta0 = model.get("tta", "")
    print(f"model: {a.model}  imgsz {model.get('imgsz')}  tta '{tta0 or 'none'}'  threads {P.THREADS}")
    thr, save_dir = a.thr, Path(a.save_dir)

    def key_action(k, img, view):
        nonlocal thr
        if k in (ord("q"), 27):
            return "quit"
        if k == ord("f"):
            model["tta"] = "" if model.get("tta") else (tta0 or "flip")
            return "rerun"
        if k in (ord("+"), ord("=")):
            thr = min(0.95, thr + 0.05)
        elif k in (ord("-"), ord("_")):
            thr = max(0.05, thr - 0.05)
        elif k == ord("s"):
            save_dir.mkdir(parents=True, exist_ok=True)
            p = save_dir / f"live_{time.strftime('%H%M%S')}.jpg"
            cv2.imwrite(str(p), view)
            print("saved", p)
        return None

    src = a.source
    if src.isdigit() or Path(src).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
        if not cap.isOpened():
            sys.exit(f"cannot open {src}")
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets, ms = run_once(model, frame)
            view = draw(frame, dets, thr, ms, model.get("tta"))
            if a.no_window:
                save_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(save_dir / f"frame_{n:05d}.jpg"), view)
                n += 1
                continue
            cv2.imshow(WIN, fit(view))
            if key_action(cv2.waitKey(1) & 0xFF, frame, view) == "quit":
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    root = Path(src)
    list_files = lambda: sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS) if root.is_dir() else [root]
    files = list_files()
    if not files:
        sys.exit(f"no images in {src}")
    if a.no_window:
        save_dir.mkdir(parents=True, exist_ok=True)
        for p in files:
            img = cv2.imread(str(p))
            dets, ms = run_once(model, img)
            cv2.imwrite(str(save_dir / f"{p.stem}_pred.jpg"), draw(img, dets, thr, ms, model.get("tta"), p.name))
            print(f"{p.name}: {ms:.0f} ms, {sum(d['score'] >= thr for d in dets)} boxes >= {thr}")
        return

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    i, cache = 0, {}
    while True:
        p = files[i]
        key = (str(p), model.get("tta"))
        if key not in cache:
            img = cv2.imread(str(p))
            if img is None:
                print("cannot read", p)
                files.pop(i)
                i %= max(len(files), 1)
                continue
            cache = {key: (img, *run_once(model, img))}  # keep only the current image
        img, dets, ms = cache[key]
        view = draw(img, dets, thr, ms, model.get("tta"), f"{i + 1}/{len(files)} {p.name}")
        cv2.imshow(WIN, fit(view))
        k = cv2.waitKeyEx(0)
        act = key_action(k & 0xFF, img, view)
        if act == "quit" or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if act == "rerun":
            continue
        if k in (ord(" "), ord("n"), 65363, 2555904, 63235):  # space, n, right arrow (Linux / Windows / macOS)
            files = list_files() or files
            i = (min(i, len(files) - 1) + 1) % len(files)
        elif k in (ord("p"), 65361, 2424832, 63234):  # p, left arrow
            files = list_files() or files
            i = (min(i, len(files) - 1) - 1) % len(files)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
