#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export BABYWATCHER_DATA="${BABYWATCHER_DATA:-$HOME/data/babywatcher}"
export DEVICE="${DEVICE:-cpu}"
if [[ -d "${ROOT}/.venv" ]]; then source "${ROOT}/.venv/bin/activate"; fi
python - << 'PY'
from babywatcher.rtmpose_runner import has_rtmlib, infer_one, find_smoke_image, print_install_hint
import sys
if not has_rtmlib():
    print("未安装 rtmlib。pip install -r requirements-rtmpose-cpu.txt")
    print_install_hint(); sys.exit(1)
img = find_smoke_image()
if img is None:
    print("先运行 python scripts/make_smoke_split.py"); sys.exit(1)
print("推理", img)
out = infer_one(img, device="cpu")
print("keypoints", type(out["keypoints"]), getattr(out["keypoints"], "shape", None))
print("rtmlib CPU smoke OK")
PY
