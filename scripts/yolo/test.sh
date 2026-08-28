#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export BABYWATCHER_DATA="${BABYWATCHER_DATA:-$HOME/data/babywatcher}"
export DEVICE="${DEVICE:-cuda:0}"
if [[ -d "${ROOT}/.venv" ]]; then source "${ROOT}/.venv/bin/activate"; fi
MODEL="${1:-${YOLO_MODEL:-yolo11s-pose.pt}}"
SRC="${BABYWATCHER_DATA}/syrip/images/validate_infant"
python - << PY
from babywatcher.yolo_runner import predict
from babywatcher.splits import load_named_split
print("frozen test stems:", load_named_split("syrip_test")[:8], "...")
predict(source="${SRC}", model="${MODEL}", name="syrip-test")
PY
