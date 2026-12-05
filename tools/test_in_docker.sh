#!/usr/bin/env bash
# Run a submission inside the organizers' scoring image: offline, 2 CPUs, Python 3.12, their library versions.
#   tools/test_in_docker.sh submission.zip path/to/images [--map]
# Prints per-image latency; with --map also mAP via tools/evaluate.py (labels in the sibling 'labels' dir).
set -euo pipefail
ZIP=$(realpath "$1"); IMGS=$(realpath "$2"); REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d); mkdir -p "$WORK/sub"; (cd "$WORK/sub" && unzip -q "$ZIP")
MODEL=$(find "$WORK/sub" -maxdepth 1 \( -name "*.onnx" -o -name "*.pt" -o -name "*.pth" \) | head -1)
echo "submission: $(ls "$WORK/sub" | tr '\n' ' ') total $(du -cb "$WORK"/sub/* | tail -1 | cut -f1) bytes"
docker run --rm --network none --cpus 2 -e PYTHONPATH=/sub:/repo \
  -v "$WORK/sub":/sub:ro -v "$IMGS":/imgs:ro -v "$REPO":/repo:ro -w /tmp najafabadiah/wildfire-eval:1 \
  python -c "
import sys, glob, time, cv2, predict as P
m = P.load_model('/sub/$(basename "$MODEL")')
fs = sorted(f for f in glob.glob('/imgs/**/*', recursive=True) if f.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp')))[:200]
ts = []
for f in fs:
    im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); t = time.perf_counter(); r = P.predict(m, im); ts.append(time.perf_counter() - t)
    assert isinstance(r, list) and all(set(d) == {'label','box','score'} and d['label'] in P.LABELS for d in r)
ts.sort(); print(f'{len(fs)} images OK in the scoring image; median {1000*ts[len(ts)//2]:.0f} ms, max {1000*ts[-1]:.0f} ms (2 threads)')
"
if [ "${3:-}" = "--map" ]; then
  LBLS="$(dirname "$IMGS")/labels"  # Ultralytics layout: .../images and .../labels side by side
  docker run --rm --network none --cpus "$(nproc)" -e PYTHONPATH=/sub:/repo -v "$WORK/sub":/sub:ro \
    -v "$IMGS":/data/images:ro -v "$LBLS":/data/labels:ro -v "$REPO/tools":/repo/tools:ro -w /tmp \
    najafabadiah/wildfire-eval:1 python -m tools.evaluate --model "/sub/$(basename "$MODEL")" --images /data/images
fi
rm -rf "$WORK"
