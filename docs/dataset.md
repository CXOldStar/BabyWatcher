# SyRIP 数据集布局

## 来源

- 页面：<https://coe.northeastern.edu/Research/AClab/SyRIP/>
- zip：`SyRIP.zip`（原始，约 313MB，嵌套标注）与 `syrip_for_train.zip`（FiDIP 训练扁平布局，约 608MB）
- 代码说明：[ostadabbas/Infant-Pose-Estimation](https://github.com/ostadabbas/Infant-Pose-Estimation)
- 论文：Huang, Fu, Liu, Ostadabbas, *Invariant Representation Learning for Infant Pose Estimation with Small Data*, FG 2021
- 扩展集（另 400 张真实训练图，需密码）：<https://coe.northeastern.edu/Research/AClab/Expanded_SyRIP/> —— **不要求**

下载脚本：`bash scripts/download_data.sh`（默认只建目录并检查；`--fetch` 才尝试 curl）。

## 本仓库使用的扁平布局

解压 `syrip_for_train.zip` 后应对齐为：

```
$BABYWATCHER_DATA/syrip/
  annotations/
    person_keypoints_train_infant.json       # 微调训练集（200 真实 + 1000 合成）
    person_keypoints_validate_infant.json    # validate_infant
    person_keypoints_train_pre_infant.json   # 可选，不需要
  images/
    train_infant/        train00001.jpg … 以及 train10001.jpg …
    validate_infant/     test0.jpg, test1.jpg, …
    train_pre_infant/    可选；作者：1904 COCO val + 2000 SURREAL，需联系。跳过
```

微调：**train_infant + person_keypoints_train_infant.json**。
验证：**validate_infant + person_keypoints_validate_infant.json**（去掉冻结 test）。

`train_pre_infant` **不是**本流水线的一部分。

## 若你解压的是 SyRIP.zip（官网 README 嵌套布局）

```
annotations/
  200R/person_keypoints_train_infant.json           # 仅 200 真实
  200R_1000S/person_keypoints_train_infant.json     # 应对齐到扁平 train json
  1000S/person_keypoints_train_infant.json
  validate100/person_keypoints_validate_infant.json # 论文 Test100
  validate500/person_keypoints_validate_infant.json # 论文 Test500
images/
  train_infant/
  validate_infant/     # 官网 README 有一处拼写 validate_infnat
```

请把 `200R_1000S` 的 json 拷到 `annotations/person_keypoints_train_infant.json`，
把 `validate500` 的 json 拷到 `annotations/person_keypoints_validate_infant.json`。
Test100（`validate100`）用于填写 `configs/splits/syrip_test.txt`。

## 划分策略

| 集合 | 内容 | 文件 |
|------|------|------|
| train | 200R+1000S | 标注 json 全量 |
| val | validate500 去掉 test | 运行时排除 `syrip_test.txt` |
| **test（冻结）** | 论文 Test100 / `validate100` | `configs/splits/syrip_test.txt` |
| smoke | 8 张 | `configs/splits/syrip_smoke.txt` |

真实 Test100 的 file_name 在未解压标注前未知，txt 里是 `test0`… 占位并标了 TODO。解压后请用 validate100 json 覆盖。

关键点为 **COCO-17**，顺序与 `src/babywatcher/coco17.py` 一致。标注格式见官网 README（`images` / `annotations` / `categories`）。

## CPU smoke 与 SYNTHETIC

没有全量 zip 时：

```bash
python scripts/make_smoke_split.py
```

会在 `$BABYWATCHER_DATA/syrip/smoke/` 写下 **8 张 PIL 合成图**（红条标注 `SYNTHETIC — NOT SyRIP`）、YOLO 标签和 COCO json。只用于证明训练脚本能跑通，**禁止**当评测或论文数据。
