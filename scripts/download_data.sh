#!/usr/bin/env bash
# 准备 SyRIP 目录骨架；可选 --fetch 尝试从东北大学静态页拉取 zip。
set -euo pipefail

DATA="${BABYWATCHER_DATA:-$HOME/data/babywatcher}"
SYRIP="${DATA}/syrip"
INDEX="https://coe.northeastern.edu/Research/AClab/SyRIP/"
ZIP_TRAIN="${INDEX}syrip_for_train.zip"

FETCH=0
if [[ "${1:-}" == "--fetch" ]]; then
  FETCH=1
fi

mkdir -p "${SYRIP}/annotations" \
         "${SYRIP}/images/train_infant" \
         "${SYRIP}/images/validate_infant" \
         "${DATA}/weights" \
         "${DATA}/results"

echo "数据根: ${DATA}"
echo "官方页: ${INDEX}"
echo "期望布局: $BABYWATCHER_DATA/syrip/{annotations,images/train_infant,images/validate_infant}"

if [[ "$FETCH" -eq 1 ]]; then
  tmp="${DATA}/_download"
  mkdir -p "$tmp"
  curl -fL --retry 3 -o "${tmp}/syrip_for_train.zip" "$ZIP_TRAIN" || echo "curl 失败，请浏览器打开 ${INDEX}"
  if [[ -f "${tmp}/syrip_for_train.zip" ]]; then
    unzip -n "${tmp}/syrip_for_train.zip" -d "${DATA}" || unzip -n "${tmp}/syrip_for_train.zip" -d "${SYRIP}" || true
  fi
else
  echo "未指定 --fetch。请打开 ${INDEX} 下载 syrip_for_train.zip 并对齐目录后重跑。"
fi

missing=0
[[ -f "${SYRIP}/annotations/person_keypoints_train_infant.json" ]] || { echo "缺失 train json"; missing=1; }
[[ -f "${SYRIP}/annotations/person_keypoints_validate_infant.json" ]] || { echo "缺失 val json"; missing=1; }
if [[ "$missing" -ne 0 ]]; then
  echo "CPU 可先: python scripts/make_smoke_split.py"
  exit 2
fi
echo "SyRIP 布局检查通过。"
