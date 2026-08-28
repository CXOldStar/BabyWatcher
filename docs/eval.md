# 评测协议

实现：`src/babywatcher/oks.py`（纯 numpy）。配置：`configs/eval.yaml`。

## OKS

与 [pycocotools.cocoeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) 一致：

- `sigmas` = 官方 COCO 17 点值（nose 0.026 … ankles 0.089），见 `OKS_SIGMA`
- `vars = (2 * sigma)^2`
- `e = ||pred-gt||^2 / vars / area / 2`，仅 `vis > 0` 的点
- 实例 OKS = `mean(exp(-e))`

面积用 GT `bbox` 的 `w*h`（或标注自带 `area`）。

## AP

阈值 `0.50:0.05:0.95`（10 档）。同一 `image_id` 内按 OKS 贪心一对一匹配，101 点插值 AP，再对阈值平均。报告 **AP / AP50 / AP75**。

这是离线简化实现：无 crowd、无 pycocotools 的全部边界情况。SyRIP 基本单人，足够做算法对比。需要与官方数字逐位对齐时，把预测写成 COCO json 再跑 `pycocotools`。

## PCK

默认阈值 0.2 × bbox 对角线。`mean_pck` 先用 OKS@0.5 匹配，未匹配 GT 记 0。

## 测试集冻结

`configs/splits/syrip_test.txt` 在实验开始后不再改。调参只用 val。最终表只写 test 上的一次结果。占位 id 未换成 validate100 真实 stem 之前，不要对外公布数字。
