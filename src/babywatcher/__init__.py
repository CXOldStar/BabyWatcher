"""BabyWatcher：婴儿姿态估计实验脚手架（COCO-17 / SyRIP）。

数据目录由环境变量 BABYWATCHER_DATA 指定，默认 ~/data/babywatcher，
永不写入本仓库。本包只提供路径、COCO-17 常量、OKS/PCK、划分与导出。
"""

from babywatcher.paths import (
    data_root,
    results_root,
    smoke_root,
    syrip_root,
    weights_root,
)
from babywatcher.coco17 import KEYPOINT_NAMES, N_KEYPOINTS, OKS_SIGMA, SKELETON

__all__ = [
    "KEYPOINT_NAMES",
    "N_KEYPOINTS",
    "OKS_SIGMA",
    "SKELETON",
    "data_root",
    "results_root",
    "smoke_root",
    "syrip_root",
    "weights_root",
]

__version__ = "0.1.0"
