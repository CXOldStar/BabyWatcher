"""数据根路径解析。

功能：从环境变量 BABYWATCHER_DATA（默认 ~/data/babywatcher）构造 Path 对象。
逻辑：expanduser + resolve；不在仓库内创建或读取图像。
"""

from __future__ import annotations

import os
from pathlib import Path

_DEFAULT_DATA = Path.home() / "data" / "babywatcher"


def data_root() -> Path:
    """功能：返回 BabyWatcher 数据根目录。

    逻辑：读 BABYWATCHER_DATA；未设置则用 ~/data/babywatcher；
    做 expanduser 后 resolve（strict=False，目录可以尚不存在）。
    """
    raw = os.environ.get("BABYWATCHER_DATA", str(_DEFAULT_DATA))
    return Path(raw).expanduser().resolve()


def syrip_root() -> Path:
    """功能：返回 SyRIP 解压根目录 $DATA/syrip。"""
    return data_root() / "syrip"


def smoke_root() -> Path:
    """功能：返回 CPU smoke 迷你数据集目录。"""
    return syrip_root() / "smoke"


def weights_root() -> Path:
    """功能：返回权重存放目录 $DATA/weights。"""
    return data_root() / "weights"


def results_root() -> Path:
    """功能：返回训练 / 评测输出根目录 $DATA/results。"""
    return data_root() / "results"


def syrip_train_ann() -> Path:
    """功能：返回微调用训练集 COCO json。"""
    return syrip_root() / "annotations" / "person_keypoints_train_infant.json"


def syrip_val_ann() -> Path:
    """功能：返回验证集 COCO json。"""
    return syrip_root() / "annotations" / "person_keypoints_validate_infant.json"


def syrip_train_images() -> Path:
    """功能：返回训练集图像目录 images/train_infant。"""
    return syrip_root() / "images" / "train_infant"


def syrip_val_images() -> Path:
    """功能：返回验证集图像目录 images/validate_infant。"""
    return syrip_root() / "images" / "validate_infant"


def ensure_data_dirs() -> None:
    """功能：创建数据根下的空目录骨架（不含下载）。"""
    for p in (
        syrip_root() / "annotations",
        syrip_train_images(),
        syrip_val_images(),
        smoke_root(),
        weights_root(),
        results_root(),
    ):
        p.mkdir(parents=True, exist_ok=True)
