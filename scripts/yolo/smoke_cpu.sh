#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export BABYWATCHER_DATA="${BABYWATCHER_DATA:-$HOME/data/babywatcher}"
export DEVICE="${DEVICE:-cpu}"
export SMOKE_MODEL="${SMOKE_MODEL:-yolo11n-pose.pt}"
if [[ -d "${ROOT}/.venv" ]]; then source "${ROOT}/.venv/bin/activate"; fi
SMOKE="${BABYWATCHER_DATA}/syrip/smoke"
if [[ ! -d "${SMOKE}/images/train" ]]; then python "${ROOT}/scripts/make_smoke_split.py"; fi
python - << 'PY'
import os
from babywatcher.yolo_runner import train
train(kind="smoke", epochs=1, batch=1, imgsz=320, device=os.environ.get("DEVICE", "cpu"), model=os.environ.get("SMOKE_MODEL", "yolo11n-pose.pt"), workers=0, name="smoke-cpu")
PY
