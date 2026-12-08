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
BG, PANEL, INK, SOFT, LINE = (24, 22, 20), (43, 32, 20), (245, 242, 238), (170, 165, 158), (70, 60, 50)
FONT, BOLD = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX
PANEL_W = 420


def text(img, s, org, scale, color=INK, font=FONT, thick=1):
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)


def clip_text(s, max_w, scale, font=FONT, thick=1):
    """Shorten s with an ellipsis until it fits max_w pixels."""
    if cv2.getTextSize(s, font, scale, thick)[0][0] <= max_w:
        return s
    while s and cv2.getTextSize(s + "...", font, scale, thick)[0][0] > max_w:
        s = s[:-1]
    return s + "..."


def draw(img_bgr, dets, thr, ms, tta, name="", size=(1600, 900), info=""):
    """The image fitted into the left of a size[0] x size[1] canvas, drawn at screen resolution
    (crisp boxes and text at any input size), and a side panel with timing and every detection's score."""
    W, H = size
    IW = W - PANEL_W
    canvas = np.full((H, W, 3), BG, np.uint8)
    h, w = img_bgr.shape[:2]
    r = min(IW / w, H / h)
    nw, nh = max(1, int(w * r)), max(1, int(h * r))
    ox, oy = (IW - nw) // 2, (H - nh) // 2
    interp = cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(img_bgr, (nw, nh), interpolation=interp)

    shown = sorted((d for d in dets if d["score"] >= thr), key=lambda d: -d["score"])
    for d in reversed(shown):  # weakest first, so the strongest boxes and labels end up on top
        x1, y1, x2, y2 = d["box"]
        x1, x2 = int(ox + x1 * r), int(ox + x2 * r)
        y1, y2 = int(oy + y1 * r), int(oy + y2 * r)
        c = COLORS.get(d["label"], (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), c, 3, cv2.LINE_AA)
        label = f'{"Vehicle" if d["label"] == "Ground vehicle" else d["label"]}  {d["score"]:.2f}'
        (tw, th), bl = cv2.getTextSize(label, BOLD, 0.6, 1)
        lh = th + bl + 10
        ly = y1 - lh if y1 - lh >= oy else y1  # above the box, or just inside it at the image's top edge
        lx = min(max(x1, ox), ox + nw - tw - 12)
        cv2.rectangle(canvas, (lx - 1, ly), (lx + tw + 12, ly + lh), c, -1)
        text(canvas, label, (lx + 6, ly + th + 5), 0.6, (255, 255, 255), BOLD)

    # side panel
    x0, pad = IW, 28
    cv2.rectangle(canvas, (x0, 0), (W, H), PANEL, -1)
    tx, tw_max = x0 + pad, PANEL_W - 2 * pad
    y = 52
    text(canvas, "Wildfire detection", (tx, y), 0.95, INK, BOLD)
    if info:
        y += 30
        text(canvas, clip_text(info, tw_max, 0.55), (tx, y), 0.55, SOFT)
    y += 40
    for k, v in (("Inference", f"{ms:.0f} ms"), ("Flip at test time", "on" if tta else "off"),
                 ("Score threshold", f"{thr:.2f}")):
        text(canvas, k, (tx, y), 0.62, SOFT)
        vw = cv2.getTextSize(v, BOLD, 0.66, 1)[0][0]
        text(canvas, v, (W - pad - vw, y), 0.66, INK, BOLD)
        y += 34
    y += 6
    cv2.line(canvas, (tx, y), (W - pad, y), LINE, 1)
    y += 40
    counts = {k: sum(d["label"] == k for d in shown) for k in COLORS}
    text(canvas, f"Detections ({len(shown)})", (tx, y), 0.75, INK, BOLD)
    y += 30
    cx = tx
    for k, v in counts.items():
        s = f"{'Vehicle' if k == 'Ground vehicle' else k} {v}"
        cv2.circle(canvas, (cx + 6, y - 6), 6, COLORS[k], -1, cv2.LINE_AA)
        text(canvas, s, (cx + 18, y), 0.55, SOFT)
        cx += 18 + cv2.getTextSize(s, FONT, 0.55, 1)[0][0] + 22
    y += 30

    footer_top = H - 112
    row = 44
    room = max(0, (footer_top - y) // row)
    for i, d in enumerate(shown[:room]):
        c = COLORS.get(d["label"], (255, 255, 255))
        lbl = "Vehicle" if d["label"] == "Ground vehicle" else d["label"]
        sc = f'{d["score"]:.2f}'
        cv2.rectangle(canvas, (tx, y - 14), (tx + 12, y - 2), c, -1)
        text(canvas, lbl, (tx + 22, y), 0.62, INK)
        sw = cv2.getTextSize(sc, BOLD, 0.62, 1)[0][0]
        text(canvas, sc, (W - pad - sw, y), 0.62, INK, BOLD)
        bx, bw = tx + 22, tw_max - 22
        cv2.rectangle(canvas, (bx, y + 8), (bx + bw, y + 13), LINE, -1)
        cv2.rectangle(canvas, (bx, y + 8), (bx + int(bw * d["score"]), y + 13), c, -1)
        y += row
    if len(shown) > room:
        text(canvas, f"+ {len(shown) - room} more", (tx, y), 0.55, SOFT)
    if not shown:
        text(canvas, "Nothing above the threshold", (tx, y), 0.6, SOFT)

    cv2.line(canvas, (tx, footer_top), (W - pad, footer_top), LINE, 1)
    if name:
        text(canvas, clip_text(name, tw_max, 0.5), (tx, footer_top + 32), 0.5, SOFT)
    text(canvas, "<- ->  image   f  flip   +/-  threshold", (tx, footer_top + 60), 0.5, SOFT)
    text(canvas, "s  save   q  quit", (tx, footer_top + 84), 0.5, SOFT)
    return canvas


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
    ap.add_argument("--size", default="1600x900", help="window size in pixels, WIDTHxHEIGHT (default 1600x900)")
    a = ap.parse_args()

    import predict as P
    P.THREADS = a.threads or (__import__("os").cpu_count() or 2)  # a laptop is not pinned to 2 cores
    model = load_model(a.model)
    tta0 = model.get("tta", "")
    print(f"model: {a.model}  imgsz {model.get('imgsz')}  tta '{tta0 or 'none'}'  threads {P.THREADS}")
    thr, save_dir = a.thr, Path(a.save_dir)
    size = tuple(int(v) for v in a.size.lower().split("x"))
    info = f"YOLO11n - INT8 weights - {model.get('imgsz')} px"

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
        if not a.no_window:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(WIN, *size)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets, ms = run_once(model, frame)
            view = draw(frame, dets, thr, ms, model.get("tta"), size=size, info=info)
            if a.no_window:
                save_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(save_dir / f"frame_{n:05d}.jpg"), view)
                n += 1
                continue
            cv2.imshow(WIN, view)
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
            cv2.imwrite(str(save_dir / f"{p.stem}_pred.jpg"), draw(img, dets, thr, ms, model.get("tta"), p.name, size, info))
            print(f"{p.name}: {ms:.0f} ms, {sum(d['score'] >= thr for d in dets)} boxes >= {thr}")
        return

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WIN, *size)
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
        view = draw(img, dets, thr, ms, model.get("tta"), f"{i + 1} / {len(files)}   {p.name}", size, info)
        cv2.imshow(WIN, view)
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
