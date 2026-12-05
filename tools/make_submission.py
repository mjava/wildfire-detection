"""Package a submission: predict.py + one model file, zipped with the files at the zip root.

  python -m tools.make_submission --model out/ft_int8.onnx --out submission.zip [--test-images val/images]
Checks: total size strictly below 6,291,456 bytes, exactly one model file, and (with --test-images)
that predict() runs and returns the expected format. Run the organizers' check_submission.py on
the folder as well before uploading.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

LIMIT = 6_291_456
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="submission.zip")
    ap.add_argument("--dir", default=None, help="folder to assemble in (default: <out without .zip>)")
    ap.add_argument("--test-images", default=None)
    a = ap.parse_args()

    d = Path(a.dir or Path(a.out).with_suffix(""))
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copy(ROOT / "predict.py", d / "predict.py")
    shutil.copy(a.model, d / Path(a.model).name)
    files = sorted(d.iterdir())
    total = sum(f.stat().st_size for f in files)
    for f in files:
        print(f"  {f.name:40s} {f.stat().st_size:>10,d} bytes")
    print(f"  {'TOTAL':40s} {total:>10,d} bytes (limit < {LIMIT:,d}, headroom {LIMIT - total:,d})")
    if total >= LIMIT:
        raise SystemExit("TOO LARGE")

    if a.test_images:
        code = (
            "import sys, cv2, glob; sys.path.insert(0, sys.argv[1]); import predict as P\n"
            "m = P.load_model(sys.argv[2])\n"
            "fs = sorted(glob.glob(sys.argv[3] + '/*'))[:5]\n"
            "for f in fs:\n"
            "    r = P.predict(m, cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB))\n"
            "    assert isinstance(r, list) and all(set(x) == {'label', 'box', 'score'} for x in r)\n"
            "    print(f.split('/')[-1], len(r), r[:1])\n"
        )
        subprocess.run([sys.executable, "-c", code, str(d), str(d / Path(a.model).name), a.test_images], check=True,
                       cwd="/")  # run from outside the repo so only the packaged predict.py is importable

    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.name)  # contents at the zip root, not inside a folder
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
