#!/usr/bin/env python3
"""生成 CPU smoke 用的 8 图迷你集。

功能：
  - 若完整 SyRIP 标注存在：从训练集抽样 8 条，写 configs/splits/syrip_smoke.txt，
    并导出 YOLO pose 标签 + COCO json 到 $BABYWATCHER_DATA/syrip/smoke/。
  - 否则：写占位 txt，并用 PIL 合成 8 张 SYNTHETIC 图（假婴儿矩形 + 17 点），
    使 YOLO pose 1 epoch 训练不因缺数据崩溃。合成图不是 SyRIP。
逻辑：始终保证 smoke 目录含 images/{train,val} 与 labels/{train,val}。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# 保证未 pip install -e 时也能 import
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from PIL import Image, ImageDraw, ImageFont

from babywatcher.coco17 import N_KEYPOINTS
from babywatcher.coco_export import write_coco_json, write_yolo_dataset
from babywatcher.paths import smoke_root, syrip_root, syrip_train_ann, syrip_train_images
from babywatcher.splits import load_ids, make_smoke, save_ids

N_SMOKE = 8
SEED = 0
IMG_SIZE = 256  # 略大于 64，避免 imgsz=320 训练过小崩溃；仍是合成图
SPLIT_TXT = REPO_ROOT / "configs" / "splits" / "syrip_smoke.txt"


def _try_font():
    """功能：尝试加载可画文字的字体，失败则 None。"""
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, 14)
        except Exception:
            continue
    return ImageFont.load_default()


def _synthetic_instance(rng: random.Random, img_id: int, w: int, h: int) -> tuple[list, list]:
    """功能：在画布内生成一个矩形“假婴儿”框和 17 个框内关键点。

    逻辑：随机框占画布 30%–70%；关键点按粗略人体拓扑（头上、肩、髋、四肢）
    加噪声，全部 clip 到框内，可见性=2。返回 (bbox xywh, kpts (17,3))。
    """
    bw = rng.randint(int(w * 0.30), int(w * 0.70))
    bh = rng.randint(int(h * 0.40), int(h * 0.75))
    x = rng.randint(2, max(2, w - bw - 2))
    y = rng.randint(2, max(2, h - bh - 2))
    bbox = [float(x), float(y), float(bw), float(bh)]

    def pt(fx, fy, jitter=0.08):
        px = x + bw * (fx + rng.uniform(-jitter, jitter))
        py = y + bh * (fy + rng.uniform(-jitter, jitter))
        px = min(max(px, x + 1), x + bw - 1)
        py = min(max(py, y + 1), y + bh - 1)
        return [px, py, 2.0]

    # nose, l_eye, r_eye, l_ear, r_ear, l_sh, r_sh, l_el, r_el, l_wr, r_wr,
    # l_hip, r_hip, l_knee, r_knee, l_ank, r_ank
    kpts = [
        pt(0.50, 0.18),
        pt(0.42, 0.15),
        pt(0.58, 0.15),
        pt(0.32, 0.18),
        pt(0.68, 0.18),
        pt(0.30, 0.38),
        pt(0.70, 0.38),
        pt(0.22, 0.55),
        pt(0.78, 0.55),
        pt(0.18, 0.70),
        pt(0.82, 0.70),
        pt(0.38, 0.62),
        pt(0.62, 0.62),
        pt(0.36, 0.78),
        pt(0.64, 0.78),
        pt(0.34, 0.93),
        pt(0.66, 0.93),
    ]
    assert len(kpts) == N_KEYPOINTS
    return bbox, kpts


def write_synthetic_smoke(n: int = N_SMOKE, seed: int = SEED) -> None:
    """功能：写出 8 张 SYNTHETIC 图 + YOLO 标签 + COCO json。

    逻辑：6 train / 2 val，保证 ultralytics val 不空。图像打上 SYNTHETIC 字样。
    """
    rng = random.Random(seed)
    out = smoke_root()
    font = _try_font()
    images: list[dict] = []
    instances: list[dict] = []
    stems = []

    n_train = max(1, n - 2)
    for i in range(n):
        split = "train" if i < n_train else "val"
        stem = f"synth_{i:03d}"
        stems.append(stem)
        w = h = IMG_SIZE
        img = Image.new("RGB", (w, h), (24, 36, 48))
        draw = ImageDraw.Draw(img)
        bbox, kpts = _synthetic_instance(rng, i, w, h)
        x, y, bw, bh = bbox
        # 假婴儿躯干
        draw.rounded_rectangle(
            [x, y, x + bw, y + bh],
            radius=12,
            fill=(196, 154, 126),
            outline=(80, 40, 30),
            width=2,
        )
        for kx, ky, _v in kpts:
            r = 3
            draw.ellipse([kx - r, ky - r, kx + r, ky + r], fill=(220, 40, 40))
        draw.rectangle([0, 0, w - 1, 22], fill=(180, 30, 30))
        draw.text((4, 4), "SYNTHETIC — NOT SyRIP", fill=(255, 255, 255), font=font)

        img_rel = f"{stem}.jpg"
        dest_dir = out / "images" / split
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / img_rel
        img.save(dest, quality=95)

        img_id = i + 1
        images.append(
            {
                "id": img_id,
                "file_name": img_rel,
                "width": w,
                "height": h,
                "is_synthetic": True,
                "image_source": "SYNTHETIC",
                "src_path": str(dest),
                "split": split,
            }
        )
        instances.append(
            {
                "id": img_id,
                "image_id": img_id,
                "bbox": bbox,
                "keypoints": kpts,
                "area": bbox[2] * bbox[3],
            }
        )

    # YOLO：按 split 分别写
    train_imgs = [im for im in images if im["split"] == "train"]
    val_imgs = [im for im in images if im["split"] == "val"]
    train_inst = [a for a in instances if any(im["id"] == a["image_id"] and im["split"] == "train" for im in images)]
    val_inst = [a for a in instances if any(im["id"] == a["image_id"] and im["split"] == "val" for im in images)]
    write_yolo_dataset(train_imgs, train_inst, out, split="train", copy_images=False)
    write_yolo_dataset(val_imgs, val_inst, out, split="val", copy_images=False)
    # 图像已直接存到 images/{split}，copy_images=False 避免重复

    write_coco_json(
        images,
        instances,
        out / "annotations" / "person_keypoints_smoke.json",
        extra_info={
            "description": "BabyWatcher SYNTHETIC smoke set — NOT SyRIP",
            "is_synthetic": True,
        },
    )
    (out / "SYNTHETIC.txt").write_text(
        "这些图像由 make_smoke_split.py 用 PIL 合成，仅用于代码路径测试，不是 SyRIP。\n",
        encoding="utf-8",
    )
    save_ids(
        SPLIT_TXT,
        stems,
        header=(
            "SYNTHETIC smoke ids（8 张）。若本地已有完整 SyRIP，重新运行 "
            "scripts/make_smoke_split.py 会改写为本抽样的真实 stem。\n"
            "格式：一行一个图像 stem。"
        ),
    )
    print(f"已写入合成 smoke: {out}  （{n} 张 SYNTHETIC 图）")
    print(f"划分: {SPLIT_TXT}")


def _export_from_coco(coco: dict, chosen_file_names: list[str], img_dir: Path) -> None:
    """功能：把抽中的真实 SyRIP 图导出为 smoke YOLO+COCO。

    逻辑：按 file_name 过滤 images/anns；复制 jpg 到 smoke/images。
    前 n-2 为 train，末 2 为 val。
    """
    name_set = set(chosen_file_names)
    images = [im for im in coco["images"] if im["file_name"] in name_set]
    # 保持 chosen 顺序
    order = {n: i for i, n in enumerate(chosen_file_names)}
    images.sort(key=lambda im: order.get(im["file_name"], 9999))
    id_set = {im["id"] for im in images}
    anns = [a for a in coco["annotations"] if a["image_id"] in id_set]

    n = len(images)
    n_train = max(1, n - 2)
    out = smoke_root()
    generic_images = []
    for i, im in enumerate(images):
        split = "train" if i < n_train else "val"
        src = img_dir / im["file_name"]
        rec = dict(im)
        rec["src_path"] = str(src)
        rec["split"] = split
        generic_images.append(rec)

    train_imgs = [im for im in generic_images if im["split"] == "train"]
    val_imgs = [im for im in generic_images if im["split"] == "val"]
    train_ids = {im["id"] for im in train_imgs}
    val_ids = {im["id"] for im in val_imgs}
    write_yolo_dataset(
        train_imgs, [a for a in anns if a["image_id"] in train_ids], out, split="train", copy_images=True
    )
    write_yolo_dataset(
        val_imgs, [a for a in anns if a["image_id"] in val_ids], out, split="val", copy_images=True
    )
    write_coco_json(
        generic_images,
        anns,
        out / "annotations" / "person_keypoints_smoke.json",
        extra_info={"description": "BabyWatcher smoke subsample of SyRIP train_infant"},
    )
    flag = out / "SYNTHETIC.txt"
    if flag.exists():
        flag.unlink()
    print(f"已从 SyRIP 抽样 {n} 张到 {out}")


def try_sample_syrip(n: int, seed: int) -> bool:
    """功能：若训练集标注与图像存在则抽样并导出，返回是否成功。

    逻辑：读 person_keypoints_train_infant.json 的 file_name 列表；
    make_smoke 抽样；缺图文件则退回合成路径。
    """
    ann = syrip_train_ann()
    img_dir = syrip_train_images()
    if not ann.is_file():
        print(f"未找到 {ann}，改用 SYNTHETIC smoke。")
        return False
    with ann.open("r", encoding="utf-8") as f:
        coco = json.load(f)
    file_names = [im["file_name"] for im in coco.get("images", [])]
    if not file_names:
        print("标注里没有 images，改用 SYNTHETIC smoke。")
        return False
    chosen = make_smoke(file_names, n=n, seed=seed)
    missing = [fn for fn in chosen if not (img_dir / fn).is_file()]
    if missing:
        print(f"抽中的图像缺失 {len(missing)} 张（例: {missing[:3]}），改用 SYNTHETIC smoke。")
        return False
    stems = [Path(fn).stem for fn in chosen]
    save_ids(
        SPLIT_TXT,
        stems,
        header="从 SyRIP train_infant 抽样的 smoke 划分（seed=0, n=8）。一行一个 stem。",
    )
    _export_from_coco(coco, chosen, img_dir)
    return True


def main() -> int:
    """功能：CLI 入口。优先真实抽样，否则合成。"""
    parser = argparse.ArgumentParser(description="生成 BabyWatcher CPU smoke 8 图集")
    parser.add_argument("-n", type=int, default=N_SMOKE, help="图像数，默认 8")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="强制写 SYNTHETIC 图，即使本地已有 SyRIP",
    )
    args = parser.parse_args()
    smoke_root().mkdir(parents=True, exist_ok=True)
    if args.synthetic or not try_sample_syrip(args.n, args.seed):
        write_synthetic_smoke(n=args.n, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
