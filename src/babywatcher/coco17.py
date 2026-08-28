"""COCO-17 人体关键点常量（与 SyRIP / Ultralytics pose 一致）。

功能：提供 17 点名称、骨架边、左右翻转索引、官方 OKS sigma。
逻辑：全部为静态常量，无 I/O。索引从 0 开始（nose=0）。

OKS_SIGMA 来源：
  COCO Keypoints 评测（pycocotools.cocoeval）官方 per-keypoint sigma：
  https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py
  数组为 [.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62,
           1.07, 1.07, .87, .87, .89, .89] / 10.0
  即 nose 0.026、eyes 0.025、ears 0.035、shoulders 0.079、elbows 0.072、
  wrists 0.062、hips 0.107、knees 0.087、ankles 0.089。
"""

from __future__ import annotations

import numpy as np

N_KEYPOINTS = 17

# COCO 官方 17 点顺序（与 SyRIP categories.keypoints 相同）
KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# 骨架边：0-based 端点对。由 COCO 1-based skeleton
# [[16,14],[14,12],[17,15],[15,13],[12,13],[6,12],[7,13],[6,7],
#  [6,8],[7,9],[8,10],[9,11],[2,3],[1,2],[1,3],[2,4],[3,5],[4,6],[5,7]]
# 减 1 得到。
SKELETON: tuple[tuple[int, int], ...] = (
    (15, 13),
    (13, 11),
    (16, 14),
    (14, 12),
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (5, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
)

# 水平翻转时关键点互换：i -> flip_idx[i]（Ultralytics coco-pose.yaml）
FLIP_IDX: tuple[int, ...] = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)

# pycocotools 官方 sigma（已除以 10）
OKS_SIGMA = np.array(
    [
        0.026,  # nose
        0.025,  # left_eye
        0.025,  # right_eye
        0.035,  # left_ear
        0.035,  # right_ear
        0.079,  # left_shoulder
        0.079,  # right_shoulder
        0.072,  # left_elbow
        0.072,  # right_elbow
        0.062,  # left_wrist
        0.062,  # right_wrist
        0.107,  # left_hip
        0.107,  # right_hip
        0.087,  # left_knee
        0.087,  # right_knee
        0.089,  # left_ankle
        0.089,  # right_ankle
    ],
    dtype=np.float64,
)

# COCO 类别（person=1）；YOLO names 用 0: person
COCO_PERSON_CATEGORY_ID = 1
YOLO_PERSON_CLASS = 0


def coco_categories() -> list[dict]:
    """功能：构造一份 COCO categories 列表（单类 person + 17 点）。

    逻辑：keypoints 用 KEYPOINT_NAMES；skeleton 转回 1-based 以兼容 COCO json。
    """
    skeleton_1based = [[a + 1, b + 1] for a, b in SKELETON]
    return [
        {
            "supercategory": "person",
            "id": COCO_PERSON_CATEGORY_ID,
            "name": "person",
            "keypoints": list(KEYPOINT_NAMES),
            "skeleton": skeleton_1based,
        }
    ]


def name_to_index() -> dict[str, int]:
    """功能：关键点名 -> 0-based 下标。

    逻辑：一次遍历 KEYPOINT_NAMES 建字典。
    """
    return {n: i for i, n in enumerate(KEYPOINT_NAMES)}
