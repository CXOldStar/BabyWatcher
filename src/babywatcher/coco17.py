"""COCO-17 人体关键点常量（与 SyRIP / Ultralytics pose 一致）。"""
from __future__ import annotations
import numpy as np
N_KEYPOINTS = 17
KEYPOINT_NAMES = ("nose","left_eye","right_eye","left_ear","right_ear","left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist","right_wrist","left_hip","right_hip","left_knee","right_knee","left_ankle","right_ankle")
SKELETON = ((15,13),(13,11),(16,14),(14,12),(11,12),(5,11),(6,12),(5,6),(5,7),(6,8),(7,9),(8,10),(1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6))
FLIP_IDX = (0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15)
OKS_SIGMA = np.array([0.026,0.025,0.025,0.035,0.035,0.079,0.079,0.072,0.072,0.062,0.062,0.107,0.107,0.087,0.087,0.089,0.089], dtype=np.float64)
COCO_PERSON_CATEGORY_ID = 1
YOLO_PERSON_CLASS = 0
def coco_categories():
    """功能：构造 COCO categories（person + 17 点）。逻辑：skeleton 转 1-based。"""
    return [{"supercategory":"person","id":1,"name":"person","keypoints":list(KEYPOINT_NAMES),"skeleton":[[a+1,b+1] for a,b in SKELETON]}]
