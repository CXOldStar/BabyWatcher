# BabyWatcher

婴儿 **COCO-17 姿态估计** 实验脚手架。目标仓库：[CXOldStar/BabyWatcher](https://github.com/CXOldStar/BabyWatcher)。

> **不是医疗器械。** 输出关键点不能用于诊断、监护决策或任何临床声称。

数据放在仓库之外：

```bash
export BABYWATCHER_DATA=${BABYWATCHER_DATA:-$HOME/data/babywatcher}
```

切勿把图像、zip、`.pt` / `.pth` 提交进 git。

## 分支地图

| 分支 | 内容 |
|------|------|
| **main** | 共享代码：路径、COCO-17、OKS、划分、导出、文档、下载脚本。v1 也包含 YOLO / RTMPose 脚本，便于先推送。 |
| **yolo11s-pose** | YOLO11s-pose 微调实验（可从 main 分出后独立改 `scripts/yolo`）。 |
| **rtmpose** | RTMPose-s / MMPose 微调实验（可从 main 分出后独立改 `scripts/rtmpose`）。 |

当前树在 main 上是完整的；两条算法分支初期可以是同一棵树，之后再分化。

## 快速开始（CPU）

```bash
git clone https://github.com/CXOldStar/BabyWatcher.git
cd BabyWatcher
export BABYWATCHER_DATA=$HOME/data/babywatcher
bash scripts/setup_env.sh
source .venv/bin/activate
bash scripts/smoke_cpu.sh              # SYNTHETIC 8 图 + OKS 自检
bash scripts/yolo/smoke_cpu.sh         # yolo11n-pose 1 epoch CPU（会下载 nano 权重）
```

无全量 SyRIP 时 smoke 会生成带 **SYNTHETIC** 水印的假图，只测代码路径。

## 数据（SyRIP）

官方页：<https://coe.northeastern.edu/Research/AClab/SyRIP/>

```bash
bash scripts/download_data.sh          # 建目录、打印中文步骤；缺文件 exit 2
# bash scripts/download_data.sh --fetch  # 才尝试 curl syrip_for_train.zip（约 608MB）
```

微调：`images/train_infant` + `person_keypoints_train_infant.json`。  
验证：`images/validate_infant` + `person_keypoints_validate_infant.json`。  
冻结测试：`configs/splits/syrip_test.txt`（论文 Test100 / validate100；真实 id 未解压前是 TODO 占位）。  
**不需要** `train_pre_infant`。扩展 SyRIP（另 400 张、需密码）也不需要。

详见 [docs/dataset.md](docs/dataset.md)。

## CPU vs RTX 4060

| | CPU | RTX 4060 |
|--|-----|----------|
| 环境 | `bash scripts/setup_env.sh` | 先按 [pytorch.org](https://pytorch.org/get-started/locally/) 装 CUDA torch，再 `bash scripts/setup_env.sh gpu` 并 `pip install -r requirements-gpu.txt` |
| YOLO | `scripts/yolo/smoke_cpu.sh`（n-pose, 1 epoch, imgsz=320） | `scripts/yolo/train.sh`（s-pose, imgsz=640） |
| RTMPose | `pip install -r requirements-rtmpose-cpu.txt` + `scripts/rtmpose/smoke_cpu.sh`（rtmlib+ONNX） | 安装 mmpose 后按 [docs/train-rtmpose.md](docs/train-rtmpose.md) 微调；未装 mmpose 时 `train.sh` 会 SKIP 且 exit 0 |
| 默认 `DEVICE` | `cpu` | `cuda:0` |

权重：`bash scripts/download_weights.sh`。

## 包结构

```
src/babywatcher/
  paths.py         BABYWATCHER_DATA → syrip/smoke/weights/results
  coco17.py        17 点名称、骨架、官方 OKS sigma
  oks.py           实例 OKS、AP 0.50:0.05:0.95、PCK
  splits.py        txt 划分；make_smoke(n=8, seed=0)
  coco_export.py   通用列表 → YOLO pose 标签 / COCO json
  yolo_runner.py   运行时注入 path 的 Ultralytics 封装
  rtmpose_runner.py rtmlib 推理；mmpose 缺失则 SKIP
```

评测协议：[docs/eval.md](docs/eval.md)。YOLO：[docs/train-yolo.md](docs/train-yolo.md)。RTMPose：[docs/train-rtmpose.md](docs/train-rtmpose.md)。CPU smoke：[docs/cpu-smoke.md](docs/cpu-smoke.md)。

## 许可

脚手架拟 MIT；SyRIP 与 FiDIP 代码按上游为**非商业**；YOLO 默认 AGPL-3.0；MMPose Apache-2.0。务必读 [LICENSE-NOTES.md](LICENSE-NOTES.md)。
