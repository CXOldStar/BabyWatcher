#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export BABYWATCHER_DATA="${BABYWATCHER_DATA:-$HOME/data/babywatcher}"
export DEVICE="${DEVICE:-cuda:0}"
if [[ -d "${ROOT}/.venv" ]]; then source "${ROOT}/.venv/bin/activate"; fi
MODEL="${1:-${YOLO_MODEL:-yolo11s-pose.pt}}"
python - << PY
from babywatcher.yolo_runner import val
val(kind="syrip", model="${MODEL}", name="syrip-val")
PY
