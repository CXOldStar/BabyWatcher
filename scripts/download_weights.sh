#!/usr/bin/env bash
# 下载 / 缓存 YOLO11-pose 与 RTMPose-s 权重，并在 $BABYWATCHER_DATA/weights 下建符号链接。
set -euo pipefail
DATA="${BABYWATCHER_DATA:-$HOME/data/babywatcher}"
W="${DATA}/weights"
mkdir -p "$W"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

echo "[YOLO] 通过 ultralytics 拉取 yolo11n-pose.pt / yolo11s-pose.pt"
if python -c "from ultralytics import YOLO" 2>/dev/null; then
  python - << 'PY'
from pathlib import Path
import os, shutil
from ultralytics import YOLO

wdir = Path(os.environ.get("BABYWATCHER_DATA", str(Path.home() / "data" / "babywatcher"))) / "weights"
wdir.mkdir(parents=True, exist_ok=True)
for name in ("yolo11n-pose.pt", "yolo11s-pose.pt"):
    print("loading", name)
    model = YOLO(name)
    src = Path(getattr(model, "ckpt_path", "") or "")
    if not src.is_file():
        # ultralytics 通常把文件下到 CWD 或其 cache
        for cand in (Path.cwd() / name, Path(name)):
            if cand.is_file():
                src = cand
                break
    dest = wdir / name
    if src.is_file():
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        try:
            dest.symlink_to(src.resolve())
            print(f"symlink {dest} -> {src.resolve()}")
        except OSError:
            shutil.copy2(src, dest)
            print(f"copied {src} -> {dest}")
    else:
        print(f"警告: 未定位到 {name} 的本地文件，ultralytics 可能已缓存，训练时仍可按文件名加载")
PY
else
  echo "未安装 ultralytics，跳过 YOLO 权重。请先 scripts/setup_env.sh"
fi

echo
echo "[RTMPose] 官方 AIC+COCO RTMPose-s 256x192："
echo "  PTH: https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth"
echo "  MMPose 配置: configs/body_2d_keypoint/rtmpose/coco/rtmpose-s_8xb256-420e_aic-coco-256x192.py"
echo "  ONNX SDK (rtmlib): https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip"
echo "  HuggingFace 镜像: https://huggingface.co/Tau-J/RTMPose"
echo
echo "可选：把 PTH 下到 ${W}/rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth"
echo "  wget -O ${W}/rtmpose-s.pth <上述 PTH URL>"
echo "或在已安装 mmpose 的环境："
echo "  mim download mmpose --config rtmpose-s_8xb256-420e_aic-coco-256x192 --dest ${W}"
echo
echo "CPU 推理不需要 PTH：rtmlib 会自行拉 ONNX。"
echo "权重目录: ${W}"
