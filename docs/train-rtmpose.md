# RTMPose 训练与推理

分支意图：GitHub `rtmpose` 专门放 MMPose 实验；v1 与 `main` 同树。

## 两条路径

| 场景 | 依赖 | 脚本 |
|------|------|------|
| CPU 推理 smoke | `rtmlib` + `onnxruntime`（`requirements-rtmpose-cpu.txt`） | `scripts/rtmpose/smoke_cpu.sh` |
| 4060 微调 | CUDA torch + mmengine + mmcv + **mmpose** | `scripts/rtmpose/train.sh` + 官方 `tools/train.py` |

默认 CPU 依赖**不含** mmpose。`train.sh` 检测不到 mmpose 时打印 SKIP 且 **exit 0**。

## 预训练

- PTH（AIC+COCO, CSPNeXt-s, 256×192）：
  `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth`
- 配置：`configs/body_2d_keypoint/rtmpose/coco/rtmpose-s_8xb256-420e_aic-coco-256x192.py`
- ONNX（rtmlib）：
  `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip`
- 镜像：<https://huggingface.co/Tau-J/RTMPose>

`bash scripts/download_weights.sh` 会打印上述 URL；mim 示例：

```bash
mim download mmpose --config rtmpose-s_8xb256-420e_aic-coco-256x192 --dest $BABYWATCHER_DATA/weights
```

## 生成 MMPose config

见 `configs/rtmpose/README.md`。自定义 py 建议放 `$BABYWATCHER_DATA/results/rtmpose/`，用 `_base_` 继承官方文件，把 `data_root` 设为 `$BABYWATCHER_DATA/syrip`，`ann_file` / `data_prefix` 指向 `train_infant` 与 `validate_infant`。保持 COCO-17。

4060 16GB：batch 从 32 降到 16/8，打开 `fp16`/`AMP`。不要在 CPU 上做完整 420 epoch 微调。
