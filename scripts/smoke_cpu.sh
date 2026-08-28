#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export BABYWATCHER_DATA="${BABYWATCHER_DATA:-$HOME/data/babywatcher}"
export DEVICE="${DEVICE:-cpu}"
if [[ -d "${ROOT}/.venv" ]]; then source "${ROOT}/.venv/bin/activate"; fi
echo "[1/3] 生成 smoke 数据"
python "${ROOT}/scripts/make_smoke_split.py"
echo "[2/3] OKS 自检"
python - << 'PY'
import numpy as np
from babywatcher.oks import oks_per_instance, coco_oks_ap, pck_from_bbox
from babywatcher.coco17 import N_KEYPOINTS
gt = np.zeros((N_KEYPOINTS, 2)); gt[:, 0] = np.linspace(10, 90, N_KEYPOINTS); gt[:, 1] = 40
pred = gt + 0.5; vis = np.full(N_KEYPOINTS, 2.0); box = [0, 0, 100, 80]
oks = oks_per_instance(pred, gt, vis, box)
assert 0.9 < oks <= 1.0
print("oks", round(oks, 4), "oks self-check OK")
PY
echo "[3/3] 下一步: bash scripts/yolo/smoke_cpu.sh  或  bash scripts/rtmpose/smoke_cpu.sh"
