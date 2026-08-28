"""从通用实例列表导出 Ultralytics pose 标签与 COCO json。

功能：bbox+17 kpts -> YOLO 一行标签；批量写 images/labels 目录；写 COCO json。
逻辑：YOLO 坐标全部归一化到 [0,1]；可见性保留 0/1/2。
  通用实例字段：
    image_id, file_name, width, height, bbox (xywh 像素),
    keypoints (51 或 (17,3) 像素 xyv), category_id(可选), score(可选),
    extra(可选 dict，会合并进 COCO ann)。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from babywatcher.coco17 import (
    COCO_PERSON_CATEGORY_ID,
    N_KEYPOINTS,
    YOLO_PERSON_CLASS,
    coco_categories,
)


def _kpts_xyv(raw: Sequence[float] | np.ndarray) -> np.ndarray:
    """功能：把关键点整理成 (17, 3) xyv。

    逻辑：接受 (17,2)/(17,3)/长度 34 或 51 的扁平数组；缺 v 则填 2。
    """
    a = np.asarray(raw, dtype=np.float64)
    if a.ndim == 2:
        if a.shape == (N_KEYPOINTS, 2):
            v = np.full((N_KEYPOINTS, 1), 2.0)
            a = np.concatenate([a, v], axis=1)
        elif a.shape == (N_KEYPOINTS, 3):
            pass
        else:
            raise ValueError(f"关键点形状非法: {a.shape}")
    elif a.ndim == 1:
        if a.size == N_KEYPOINTS * 2:
            a = np.concatenate(
                [a.reshape(N_KEYPOINTS, 2), np.full((N_KEYPOINTS, 1), 2.0)], axis=1
            )
        elif a.size == N_KEYPOINTS * 3:
            a = a.reshape(N_KEYPOINTS, 3)
        else:
            raise ValueError(f"关键点长度非法: {a.size}")
    else:
        raise ValueError(f"关键点维度非法: {a.ndim}")
    return a


def clip01(x: float) -> float:
    """功能：把标量裁剪到 [0, 1]。

    逻辑：用于 YOLO 归一化坐标，避免数值越界导致训练崩溃。
    """
    return float(min(1.0, max(0.0, x)))


def instance_to_yolo_line(
    bbox_xywh: Sequence[float],
    keypoints: Sequence[float] | np.ndarray,
    img_w: int,
    img_h: int,
    cls: int = YOLO_PERSON_CLASS,
) -> str:
    """功能：一条实例转 Ultralytics pose 标签行。

    逻辑：class xc yc w h x1 y1 v1 ... x17 y17 v17，全部相对宽高归一化。
    bbox 为像素 xywh；v 保持原值（通常 0/1/2）。宽高<=0 时抛错。
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError("图像宽高必须为正")
    x, y, w, h = (float(v) for v in bbox_xywh[:4])
    xc = clip01((x + w / 2.0) / img_w)
    yc = clip01((y + h / 2.0) / img_h)
    nw = clip01(w / img_w)
    nh = clip01(h / img_h)
    k = _kpts_xyv(keypoints)
    parts = [str(int(cls)), f"{xc:.6f}", f"{yc:.6f}", f"{nw:.6f}", f"{nh:.6f}"]
    for i in range(N_KEYPOINTS):
        parts.append(f"{clip01(k[i, 0] / img_w):.6f}")
        parts.append(f"{clip01(k[i, 1] / img_h):.6f}")
        parts.append(f"{int(k[i, 2])}")
    return " ".join(parts)


def instances_to_yolo_file(
    instances: Sequence[dict[str, Any]],
    img_w: int,
    img_h: int,
    out_txt: str | Path,
) -> None:
    """功能：同一张图的多实例写成一个 YOLO txt。

    逻辑：逐实例 instance_to_yolo_line，空实例则写空文件（负样本）。
    """
    p = Path(out_txt)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        instance_to_yolo_line(
            inst["bbox"], inst["keypoints"], img_w, img_h, cls=inst.get("cls", YOLO_PERSON_CLASS)
        )
        for inst in instances
    ]
    p.write_text(("\n".join(lines) + ("\n" if lines else "")), encoding="utf-8")


def write_yolo_dataset(
    images: Sequence[dict[str, Any]],
    instances: Sequence[dict[str, Any]],
    out_root: str | Path,
    split: str = "train",
    copy_images: bool = True,
) -> Path:
    """功能：把通用列表导出为 Ultralytics pose 目录（images/split + labels/split）。

    逻辑：
      images: {id, file_name, width, height, src_path?}
      instances: {image_id, bbox, keypoints, ...}
      按 image_id 聚合写 labels；若 copy_images 且 src_path 存在则复制到 images/split。
    返回 labels 目录。
    """
    out = Path(out_root)
    img_dir = out / "images" / split
    lab_dir = out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)

    by_img: dict[Any, list[dict[str, Any]]] = {}
    for inst in instances:
        by_img.setdefault(inst["image_id"], []).append(inst)

    for im in images:
        stem = Path(im["file_name"]).stem
        w, h = int(im["width"]), int(im["height"])
        instances_to_yolo_file(by_img.get(im["id"], []), w, h, lab_dir / f"{stem}.txt")
        src = im.get("src_path")
        dest = img_dir / Path(im["file_name"]).name
        if copy_images and src:
            src_p = Path(src)
            if src_p.is_file() and src_p.resolve() != dest.resolve():
                shutil.copy2(src_p, dest)
    return lab_dir


def write_coco_json(
    images: Sequence[dict[str, Any]],
    instances: Sequence[dict[str, Any]],
    out_json: str | Path,
    extra_info: dict[str, Any] | None = None,
) -> Path:
    """功能：把通用列表写成 COCO keypoints json。

    逻辑：images 字段原样取出 id/file_name/width/height 及可选 is_synthetic；
    annotations 由 bbox+keypoints 生成，area 缺省为 w*h，category_id 默认 1。
    """
    coco_images = []
    for im in images:
        rec = {
            "id": int(im["id"]) if _is_intlike(im["id"]) else im["id"],
            "file_name": Path(im["file_name"]).name,
            "width": int(im["width"]),
            "height": int(im["height"]),
        }
        for k in ("is_synthetic", "is_labeled", "image_source"):
            if k in im:
                rec[k] = im[k]
        coco_images.append(rec)

    anns = []
    for i, inst in enumerate(instances):
        k = _kpts_xyv(inst["keypoints"])
        bbox = [float(x) for x in inst["bbox"][:4]]
        area = float(inst.get("area", max(bbox[2], 0.0) * max(bbox[3], 0.0)))
        img_id = inst["image_id"]
        rec = {
            "id": int(inst.get("id", i + 1)),
            "image_id": int(img_id) if _is_intlike(img_id) else img_id,
            "category_id": int(inst.get("category_id", COCO_PERSON_CATEGORY_ID)),
            "bbox": bbox,
            "area": area,
            "iscrowd": int(inst.get("iscrowd", 0)),
            "keypoints": k.reshape(-1).tolist(),
            "num_keypoints": int(np.sum(k[:, 2] > 0)),
        }
        if "score" in inst:
            rec["score"] = float(inst["score"])
        extra = inst.get("extra")
        if isinstance(extra, dict):
            rec.update(extra)
        anns.append(rec)

    info = {"description": "BabyWatcher export"}
    if extra_info:
        info.update(extra_info)

    payload = {
        "info": info,
        "images": coco_images,
        "annotations": anns,
        "categories": coco_categories(),
    }
    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_coco_json(path: str | Path) -> dict[str, Any]:
    """功能：读取 COCO json 为 dict。

    逻辑：utf-8 json.load，不做 schema 校验。
    """
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def coco_to_generic(coco: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """功能：COCO json -> (images, instances) 通用列表。

    逻辑：按 image id 建索引；ann.keypoints 保持 51 长；补 width/height。
    """
    images = list(coco.get("images", []))
    anns = list(coco.get("annotations", []))
    return images, anns


def _is_intlike(v: Any) -> bool:
    """功能：判断值能否安全转为 int（含数字字符串）。"""
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    if isinstance(v, str) and v.isdigit():
        return True
    return False



def export_syrip_to_yolo(
    ann_json: str | Path,
    image_dir: str | Path,
    out_root: str | Path,
    split: str,
) -> Path:
    """功能：把一份 SyRIP COCO json + 图像目录导出为 YOLO pose split。

    逻辑：load_coco_json -> 给每张图填 src_path -> write_yolo_dataset。
    out_root 通常是 $DATA/syrip/yolo。
    """
    coco = load_coco_json(ann_json)
    image_dir = Path(image_dir)
    images = []
    for im in coco.get("images", []):
        rec = dict(im)
        rec["src_path"] = str(image_dir / Path(im["file_name"]).name)
        images.append(rec)
    return write_yolo_dataset(
        images, coco.get("annotations", []), out_root, split=split, copy_images=True
    )
