# YOLO11-pose 训练

分支意图：GitHub `yolo11s-pose` 专门放 YOLO 实验；v1 时与 `main` 同树。

## 环境

```bash
bash scripts/setup_env.sh          # CPU 依赖含 ultralytics
# GPU（4060）：先按 pytorch.org 装 CUDA torch，再
bash scripts/setup_env.sh gpu
pip install -r requirements-gpu.txt
export DEVICE=cuda:0
export BABYWATCHER_DATA=$HOME/data/babywatcher
```

权重：`bash scripts/download_weights.sh` 会 `YOLO('yolo11n-pose.pt'); YOLO('yolo11s-pose.pt')`，并尝试链到 `$BABYWATCHER_DATA/weights`。

## 数据

YOLO 需要 `images/` + `labels/`。`scripts/yolo/train.sh` 若发现 `$BABYWATCHER_DATA/syrip/yolo` 不存在，会从 SyRIP COCO json 导出（`coco_export.export_syrip_to_yolo`）。

运行时 yaml 由 `babywatcher.yolo_runner.write_runtime_yaml` 生成，把模板里的 `PLACEHOLDER_*` 换成 `BABYWATCHER_DATA` 绝对路径。仓库内 `configs/yolo/*.yaml` 保持可提交。

- `kpt_shape: [17, 3]`
- `flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]`
- `names: {0: person}`

## 命令

```bash
bash scripts/yolo/smoke_cpu.sh     # DEVICE=cpu, SMOKE_MODEL=yolo11n-pose.pt, epochs=1, batch=1, imgsz=320, workers=0
bash scripts/yolo/train.sh         # YOLO_MODEL=yolo11s-pose.pt 默认
bash scripts/yolo/val.sh [weights]
bash scripts/yolo/test.sh [weights]
```

产物写到 `$BABYWATCHER_DATA/results/yolo/`，不进 git。Ultralytics 默认 AGPL-3.0，见 `LICENSE-NOTES.md`。
