#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export BABYWATCHER_DATA="${BABYWATCHER_DATA:-$HOME/data/babywatcher}"
export DEVICE="${DEVICE:-cuda:0}"
if [[ -d "${ROOT}/.venv" ]]; then source "${ROOT}/.venv/bin/activate"; fi
YOLO_DIR="${BABYWATCHER_DATA}/syrip/yolo"
if [[ ! -d "${YOLO_DIR}/images/train" ]]; then
  python - << 'PY'
from babywatcher.coco_export import export_syrip_to_yolo
from babywatcher.paths import syrip_root, syrip_train_ann, syrip_val_ann, syrip_train_images, syrip_val_images
ann_t, ann_v = syrip_train_ann(), syrip_val_ann()
if not ann_t.is_file():
    raise SystemExit(f"缺少 {ann_t}")
out = syrip_root() / "yolo"
export_syrip_to_yolo(ann_t, syrip_train_images(), out, split="train")
if ann_v.is_file():
    export_syrip_to_yolo(ann_v, syrip_val_images(), out, split="val")
print("exported", out)
PY
fi
python - << 'PY'
from babywatcher.yolo_runner import train
import os
train(kind="syrip", epochs=int(os.environ.get("EPOCHS", "50")), batch=int(os.environ.get("BATCH", "8")), imgsz=int(os.environ.get("IMGSZ", "640")), name="syrip-yolo11s-pose")
PY
