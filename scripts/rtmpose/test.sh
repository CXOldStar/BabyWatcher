#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export BABYWATCHER_DATA="${BABYWATCHER_DATA:-$HOME/data/babywatcher}"
if [[ -d "${ROOT}/.venv" ]]; then source "${ROOT}/.venv/bin/activate"; fi
python - << 'PY'
from babywatcher.rtmpose_runner import has_mmpose, has_rtmlib, infer_one, find_smoke_image
from babywatcher.splits import load_named_split
from babywatcher.paths import syrip_val_images
print("frozen test:", load_named_split("syrip_test")[:5])
if has_rtmlib():
    img = find_smoke_image()
    val = syrip_val_images()
    if val.is_dir():
        jpgs = sorted(val.glob("*.jpg"))
        if jpgs: img = jpgs[0]
    if img is None:
        print("没有可推理的图像。先 python scripts/make_smoke_split.py")
    else:
        out = infer_one(img)
        print("rtmlib infer", img)
elif has_mmpose():
    print("请用 mmpose tools/test.py")
else:
    print("SKIP: pip install -r requirements-rtmpose-cpu.txt")
PY
