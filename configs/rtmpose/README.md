# RTMPose / MMPose 配置如何生成

本仓库**不** vendoring 整份 MMPose。4060 微调时请克隆 [mmpose](https://github.com/open-mmlab/mmpose) 并用其配置继承。

## 1. 起点（官方 AIC+COCO RTMPose-s 256×192）

- 配置：`configs/body_2d_keypoint/rtmpose/coco/rtmpose-s_8xb256-420e_aic-coco-256x192.py`
- 权重：`https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth`

## 2. 把数据根指到 `$BABYWATCHER_DATA/syrip`

在自定义 config（建议放 `$BABYWATCHER_DATA/results/rtmpose/syrip_rtmpose_s.py`，不要进 git）里：

```python
_base_ = ['<mmpose>/configs/body_2d_keypoint/rtmpose/coco/rtmpose-s_8xb256-420e_aic-coco-256x192.py']

data_root = '/ABS/PATH/TO/data/babywatcher/syrip/'  # 用环境变量展开后的绝对路径
dataset_type = 'CocoDataset'

train_dataloader = dict(
    batch_size=16,  # 4060 16GB 可从 32 往下试
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode='topdown',
        ann_file='annotations/person_keypoints_train_infant.json',
        data_prefix=dict(img='images/train_infant/'),
    ),
)
val_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/person_keypoints_validate_infant.json',
        data_prefix=dict(img='images/validate_infant/'),
    ),
)
test_dataloader = val_dataloader
```

关键点必须保持 COCO-17 顺序（见 `src/babywatcher/coco17.py`）。不要改 `codec` 的 256×192，除非你知道在改输入尺寸。

## 3. CPU 不要走这条路径

CPU smoke 用 `rtmlib` + ONNX：`scripts/rtmpose/smoke_cpu.sh`。
未装 mmpose 时 `scripts/rtmpose/train.sh` 会打印 `SKIP` 并以 0 退出。
