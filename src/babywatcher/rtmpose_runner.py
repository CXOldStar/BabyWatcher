"""RTMPose 封装：CPU 用 rtmlib+ONNX 推理；GPU 微调走 MMPose（可选）。

功能：探测依赖、单图推理、训练入口（缺 mmpose 时 SKIP 并 exit 0）。
逻辑：推理不依赖 mmpose；4060 微调必须按官方安装 mmengine/mmcv/mmpose。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from babywatcher.paths import results_root, smoke_root, weights_root

# OpenMMLab 官方 AIC+COCO RTMPose-s 256x192（MMPose 微调起点）
RTMPOSE_S_PTH = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
    "rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth"
)
RTMPOSE_S_CFG = (
    "configs/body_2d_keypoint/rtmpose/coco/"
    "rtmpose-s_8xb256-420e_aic-coco-256x192.py"
)
# rtmlib ONNX SDK（body7，17 点）；服务器不稳定时走 HuggingFace 镜像
RTMPOSE_S_ONNX_ZIP = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip"
)
RTMPOSE_HF_MIRROR = "https://huggingface.co/Tau-J/RTMPose"


def has_rtmlib() -> bool:
    """功能：是否已安装 rtmlib。

    逻辑：尝试 import rtmlib；失败返回 False。
    """
    try:
        import rtmlib  # noqa: F401
    except ImportError:
        return False
    return True


def has_mmpose() -> bool:
    """功能：是否已安装 mmpose（训练栈）。

    逻辑：尝试 import mmpose。
    """
    try:
        import mmpose  # noqa: F401
    except ImportError:
        return False
    return True


def _normalize_mode(name: str | None) -> str:
    """功能：把 RTMPose 型号名映射成 rtmlib Body.mode。

    逻辑：rtmlib 0.0.16 的 Body.MODE 只有 lightweight / balanced / performance
    （不是 t/s/m/l）。lightweight = YOLOX-tiny + RTMPose-s，作为 CPU 默认。
    """
    raw = (name or os.environ.get("RTMPOSE_MODEL", "rtmpose-s")).lower().strip()
    if raw in {"lightweight", "balanced", "performance"}:
        return raw
    # 避免 "t" in "rtmpose" 误匹配 tiny
    if "tiny" in raw or raw.endswith(("-t", "_t")) or raw in {"t", "rtmpose-t"}:
        return "lightweight"
    if raw.endswith(("-s", "_s")) or raw in {"s", "rtmpose-s"}:
        return "lightweight"
    if raw.endswith(("-m", "_m")) or raw in {"m", "rtmpose-m"}:
        return "balanced"
    if raw.endswith(("-l", "_l", "-x", "_x")) or raw in {"l", "x", "rtmpose-l", "rtmpose-x"}:
        return "performance"
    return "lightweight"


def _mode() -> str:
    """功能：当前环境对应的 rtmlib mode。"""
    return _normalize_mode(None)


def infer_one(
    image_path: str | Path,
    device: str | None = None,
    mode: str | None = None,
    backend: str = "onnxruntime",
) -> Any:
    """功能：用 rtmlib 对单张图做 RTMPose 推理（COCO-17）。

    逻辑：
      1. 缺 rtmlib 则抛错并提示 pip install -r requirements-rtmpose-cpu.txt。
      2. 构造 Body(to_openpose=False) 以得到 COCO 17 点而非 OpenPose。
      3. 返回 rtmlib 的 keypoints / scores。
    不加载 mmpose。
    """
    if not has_rtmlib():
        raise RuntimeError(
            "未安装 rtmlib。CPU 推理请执行: pip install -r requirements-rtmpose-cpu.txt"
        )
    import numpy as np
    from PIL import Image

    try:
        from rtmlib import Body
    except Exception:
        # 较新 rtmlib 可能把 Body 放在 rtmlib.tools 或 PoseTracker
        try:
            from rtmlib.tools import Body  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "已安装 rtmlib 但无法 import Body。请查看 rtmlib 版本的 API："
                "https://github.com/Tau-J/rtmlib"
            ) from e

    device = device or os.environ.get("DEVICE", "cpu")
    mode = _normalize_mode(mode)
    img = np.asarray(Image.open(image_path).convert("RGB"))
    body = Body(to_openpose=False, mode=mode, backend=backend, device=device)
    keypoints, scores = body(img)
    return {"keypoints": keypoints, "scores": scores, "image": str(image_path)}


def find_smoke_image() -> Path | None:
    """功能：在 smoke 目录里找一张可用于推理的图片。

    逻辑：优先 images/train 或 images/val 下第一张 jpg；没有则 None。
    """
    for sub in ("images/train", "images/val", "images", "."):
        d = smoke_root() / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.jpg")):
            return p
        for p in sorted(d.glob("*.png")):
            return p
    return None


def train_or_skip(
    config: str | None = None,
    work_dir: str | Path | None = None,
) -> int:
    """功能：尝试 MMPose 训练；未安装则打印 SKIP 并返回 0。

    逻辑：CPU 默认不跑完整微调。缺 mmpose 时不算失败（exit 0），
    以便 scripts/rtmpose/train.sh 在无 GPU 环境保持绿灯。
    已安装则打印应使用的 mim / python 命令（本脚手架不内嵌 mmpose 训练循环）。
    """
    work_dir = Path(work_dir) if work_dir else (results_root() / "rtmpose")
    work_dir.mkdir(parents=True, exist_ok=True)
    if not has_mmpose():
        print(
            "SKIP: 未检测到 mmpose。CPU 环境请改用 "
            "scripts/rtmpose/smoke_cpu.sh（rtmlib+onnx 推理）。"
        )
        print("4060 微调需要按 MMPose 官方文档安装 CUDA 版 mmengine/mmcv/mmpose。")
        print(f"  预训练: {RTMPOSE_S_PTH}")
        print(f"  配置模板: {RTMPOSE_S_CFG}")
        print("  详见 docs/train-rtmpose.md")
        return 0
    print("已检测到 mmpose。请用下列命令在 GPU 上微调（本仓库不内嵌训练循环）：")
    cfg = config or RTMPOSE_S_CFG
    print(
        f"  python tools/train.py {cfg} "
        f"--work-dir {work_dir} "
        f"--cfg-options model.backbone.init_cfg.checkpoint={weights_root() / 'rtmpose-s.pth'}"
    )
    return 0


def print_install_hint() -> None:
    """功能：打印 rtmlib / mmpose 安装说明。"""
    print("CPU 推理: pip install -r requirements-rtmpose-cpu.txt")
    print("GPU 微调: 先装 CUDA torch，再按 https://mmpose.readthedocs.io/en/latest/installation.html")
    print(f"ONNX zip: {RTMPOSE_S_ONNX_ZIP}")
    print(f"PTH AIC+COCO: {RTMPOSE_S_PTH}")
    print(f"镜像: {RTMPOSE_HF_MIRROR}")
