# CPU smoke

目的：在没有 GPU、没有全量 SyRIP 的机器上验证**代码路径**。

```bash
export BABYWATCHER_DATA=$HOME/data/babywatcher
bash scripts/setup_env.sh
bash scripts/smoke_cpu.sh                 # 合成/抽样 8 图 + OKS 自检
bash scripts/yolo/smoke_cpu.sh            # YOLO11n-pose 1 epoch, batch=1, imgsz=320, workers=0, device=cpu
pip install -r requirements-rtmpose-cpu.txt
bash scripts/rtmpose/smoke_cpu.sh         # rtmlib+onnx 单图推理
```

YOLO smoke 若缺数据会提示运行 `python scripts/make_smoke_split.py`。

RTMPose **训练**在 CPU / 无 mmpose 时：`bash scripts/rtmpose/train.sh` 打印 `SKIP` 并以 **0** 退出。推理 smoke 不需要 mmpose。4060 微调才需要完整 MMPose，见 `docs/train-rtmpose.md`。

合成图带 `SYNTHETIC` 水印，指标无科研意义。
