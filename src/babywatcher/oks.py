"""COCO 风格 OKS / AP / PCK（纯 numpy，无 GPU）。"""
from __future__ import annotations
from typing import Iterable, Sequence
import numpy as np
from babywatcher.coco17 import N_KEYPOINTS, OKS_SIGMA
OKS_THRESHOLDS = np.round(np.arange(0.50, 0.96, 0.05), 2)

def _as_xy(arr, n=N_KEYPOINTS):
    """功能：整理成 (K,2)。逻辑：允许 (K,2)/(K,3)或扁平向量。"""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        if a.size == n * 2: a = a.reshape(n, 2)
        elif a.size == n * 3: a = a.reshape(n, 3)[:, :2]
        else: raise ValueError(f"无法解析长度 {a.size}")
    elif a.ndim == 2:
        if a.shape[0] != n: raise ValueError(f"关键点数应为 {n}")
        a = a[:, :2]
    else: raise ValueError(f"维度非法 {a.shape}")
    return a

def _as_vis(vis, n=N_KEYPOINTS):
    """功能：可见性 (K,)，>0 参与 OKS。"""
    if vis is None: return np.full(n, 2.0)
    v = np.asarray(vis, dtype=np.float64).reshape(-1)
    if v.size != n: raise ValueError("可见性长度不匹配")
    return v

def bbox_area_xywh(box):
    _x, _y, w, h = (float(v) for v in box[:4])
    return max(w, 0.0) * max(h, 0.0)

def oks_per_instance(pred_xy, gt_xy, vis, bbox_area, sigmas=None):
    """功能：单实例 COCO OKS。逻辑：vars=(2*sigma)^2, e=d^2/vars/area/2。"""
    pred, gt, vg = _as_xy(pred_xy), _as_xy(gt_xy), _as_vis(vis)
    sigmas = OKS_SIGMA if sigmas is None else np.asarray(sigmas, dtype=np.float64).reshape(-1)
    if isinstance(bbox_area, (list, tuple, np.ndarray)) and np.size(bbox_area) == 4:
        area = bbox_area_xywh(bbox_area)
    else:
        area = float(np.asarray(bbox_area).reshape(-1)[0])
    area = max(area, np.spacing(1))
    mask = vg > 0
    if not np.any(mask): return 0.0
    d2 = np.sum((pred - gt) ** 2, axis=1)
    e = d2 / ((sigmas * 2.0) ** 2) / area / 2.0
    return float(np.mean(np.exp(-e[mask])))

def pck(pred_xy, gt_xy, vis, ref_len, threshold=0.2):
    """功能：单实例 PCK。"""
    pred, gt, vg = _as_xy(pred_xy), _as_xy(gt_xy), _as_vis(vis)
    mask = vg > 0
    if not np.any(mask) or ref_len <= 0: return 0.0
    dist = np.linalg.norm(pred[mask] - gt[mask], axis=1)
    return float(np.mean(dist < (threshold * float(ref_len))))

def pck_from_bbox(pred_xy, gt_xy, vis, bbox_xywh, threshold=0.2):
    """功能：用框对角线归一化的 PCK。"""
    _x, _y, w, h = (float(v) for v in bbox_xywh[:4])
    return pck(pred_xy, gt_xy, vis, float(np.hypot(max(w,0), max(h,0))), threshold)

def _greedy_match(oks_mat, thr):
    n_pred, n_gt = oks_mat.shape
    pred_to_gt = np.full(n_pred, -1, dtype=np.int32)
    gt_used = np.zeros(n_gt, dtype=bool)
    if n_pred == 0 or n_gt == 0: return pred_to_gt, gt_used
    for flat in np.argsort(-oks_mat, axis=None):
        i, j = divmod(int(flat), n_gt)
        if oks_mat[i, j] < thr: break
        if pred_to_gt[i] >= 0 or gt_used[j]: continue
        pred_to_gt[i] = j; gt_used[j] = True
    return pred_to_gt, gt_used

def _ap_from_pr(tp, scores, n_gt):
    if n_gt <= 0 or tp.size == 0: return 0.0
    order = np.argsort(-scores)
    tp = tp[order].astype(np.float64); fp = 1.0 - tp
    tp_cum, fp_cum = np.cumsum(tp), np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, np.spacing(1))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    rec_grid = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(recall, rec_grid, side="left")
    prec_at = np.zeros_like(rec_grid); valid = idx < len(precision)
    prec_at[valid] = precision[idx[valid]]
    return float(np.mean(prec_at))

def coco_oks_ap(predictions, ground_truths, thresholds=OKS_THRESHOLDS, sigmas=None):
    """功能：OKS-AP / AP50 / AP75。逻辑：同 image_id 内贪心匹配。"""
    thresholds = np.asarray(list(thresholds), dtype=np.float64)
    gts_by_img, preds_by_img = {}, {}
    for g in ground_truths: gts_by_img.setdefault(g["image_id"], []).append(g)
    for p in predictions: preds_by_img.setdefault(p["image_id"], []).append(p)
    n_gt = len(ground_truths); ap_list = []
    for thr in thresholds:
        tps, scores = [], []
        for img_id, preds in preds_by_img.items():
            gts = gts_by_img.get(img_id, [])
            oks_mat = np.zeros((len(preds), max(len(gts), 1)))
            if gts:
                for i, pr in enumerate(preds):
                    for j, gt in enumerate(gts):
                        oks_mat[i, j] = oks_per_instance(pr["xy"], gt["xy"], gt.get("vis"), gt.get("area", gt.get("bbox")), sigmas=sigmas)
            else:
                oks_mat = np.zeros((len(preds), 0))
            pred_to_gt, _ = _greedy_match(oks_mat, float(thr))
            for i, pr in enumerate(preds):
                tps.append(1.0 if pred_to_gt[i] >= 0 else 0.0)
                scores.append(float(pr.get("score", 1.0)))
        ap_list.append(_ap_from_pr(np.asarray(tps), np.asarray(scores), n_gt))
    aps = np.asarray(ap_list)
    def _ap_at(t):
        loc = np.where(np.isclose(thresholds, t))[0]
        return float(aps[loc[0]]) if loc.size else float("nan")
    return {"AP": float(np.mean(aps)) if aps.size else 0.0, "AP50": _ap_at(0.50), "AP75": _ap_at(0.75), "n_gt": n_gt, "n_pred": len(predictions)}

def mean_pck(predictions, ground_truths, threshold=0.2):
    """功能：OKS@0.5 匹配后宏平均 PCK。"""
    gts_by_img, preds_by_img = {}, {}
    for g in ground_truths: gts_by_img.setdefault(g["image_id"], []).append(g)
    for p in predictions: preds_by_img.setdefault(p["image_id"], []).append(p)
    pcks = []
    for img_id, gts in gts_by_img.items():
        preds = preds_by_img.get(img_id, [])
        oks_mat = np.zeros((len(preds), len(gts)))
        for i, pr in enumerate(preds):
            for j, gt in enumerate(gts):
                oks_mat[i, j] = oks_per_instance(pr["xy"], gt["xy"], gt.get("vis"), gt.get("area", gt.get("bbox")))
        pred_to_gt, _ = _greedy_match(oks_mat, 0.5)
        gt_to_pred = {int(pred_to_gt[i]): i for i in range(len(preds)) if pred_to_gt[i] >= 0}
        for j, gt in enumerate(gts):
            if j not in gt_to_pred: pcks.append(0.0); continue
            pr = preds[gt_to_pred[j]]
            box = gt.get("bbox") or (0.0, 0.0, 1.0, 1.0)
            pcks.append(pck_from_bbox(pr["xy"], gt["xy"], gt.get("vis"), box, threshold=threshold))
    return float(np.mean(pcks)) if pcks else 0.0
