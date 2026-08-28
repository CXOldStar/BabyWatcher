# 许可证与数据使用说明（非法律意见）

BabyWatcher 仓库本身的脚手架代码以 **MIT** 为目标许可（见计划中的 `LICENSE`；若根目录尚无 LICENSE 文件，推送 GitHub 时请补上）。
第三方权重、数据集、依赖各有自己的条款，**不能**因为出现在本 README 里就被当成 MIT。

## 数据集

| 资源 | 来源 | 使用注意 |
|------|------|----------|
| **SyRIP** | [AClab SyRIP](https://coe.northeastern.edu/Research/AClab/SyRIP/) ；论文 Huang et al., FG 2021 | FiDIP 官方 README 写明其**代码仅限非商业**。数据集含从 Google Images / YouTube 收集的真实婴儿图像。使用前阅读页面与论文，联系 ostadabbas@ece.neu.edu / xhuang@ece.neu.edu 确认你的场景。 |
| **Expanded SyRIP** | [Expanded_SyRIP](https://coe.northeastern.edu/Research/AClab/Expanded_SyRIP/) | 额外约 400 张真实训练图，**需要向作者要密码**。本仓库流水线**不依赖**扩展集。 |
| **train_pre_infant** | COCO val2017 子集 + SURREAL 合成成人 | 作者称需联系索取。本仓库微调 **不需要** 该目录。COCO 与 SURREAL 各有许可。 |
| **SYNTHETIC smoke** | `scripts/make_smoke_split.py` 用 PIL 画的矩形 | 仅代码路径测试，**不是** SyRIP，不可当作婴儿数据或评测数字。 |

把数据放在 `$BABYWATCHER_DATA`（默认 `~/data/babywatcher`），**不要**提交图像、标注 zip 或权重到 git。

## 模型与库

| 资源 | 许可（以上游为准） | 备注 |
|------|-------------------|------|
| Ultralytics YOLO11-pose | AGPL-3.0（默认） | 闭源分发需商业许可。权重 `yolo11n-pose.pt` / `yolo11s-pose.pt` 随 ultralytics 下载。 |
| MMPose / RTMPose | Apache-2.0（mmpose） | 预训练 `rtmpose-s_simcc-aic-coco_...pth` 来自 OpenMMLab model zoo。 |
| rtmlib | Apache-2.0 | CPU ONNX 推理。权重镜像见 HuggingFace `Tau-J/RTMPose`。 |
| numpy / pillow / pyyaml / tqdm | 各自 BSD/HPND/MIT | 见 PyPI。 |

## 不是医疗器械

本项目是研究用姿态估计脚手架。输出的关键点**不能**用于诊断、监护决策、临床设备或任何医疗声称。名称 BabyWatcher 不构成监管意义上的监视或监护产品。
