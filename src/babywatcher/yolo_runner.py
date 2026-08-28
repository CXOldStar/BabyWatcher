"""Ultralytics YOLO11-pose 训练 / 验证 / 测试封装。

功能：根据 BABYWATCHER_DATA 写出带绝对 path 的临时 yaml，再调用 YOLO。
逻辑：仓库内 configs/yolo/*.yaml 的 path 是占位符；真正路径在运行时注入，
这样数据永不进 git。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from babywatcher.paths import results_root, smoke_root, syrip_root, weights_root

REPO_ROOT = Path(__file__).resolve().parents[2]
YOLO_CFG_DIR = REPO_ROOT / "configs" / "yolo"


def _device() -> str:
    """功能：读取 DEVICE 环境变量，默认 cpu。

    逻辑：os.environ.get；未设置则 cpu，便于笔记本无 GPU 时跑 smoke。
    """
    return os.environ.get("DEVICE", "cpu")


def _model_name(smoke: bool = False) -> str:
    """功能：选择权重文件名。

    逻辑：smoke 用 SMOKE_MODEL（默认 yolo11n-pose.pt），
    否则 YOLO_MODEL（默认 yolo11s-pose.pt）。
    """
    if smoke:
        return os.environ.get("SMOKE_MODEL", "yolo11n-pose.pt")
    return os.environ.get("YOLO_MODEL", "yolo11s-pose.pt")


def resolve_model_path(name: str | None = None, smoke: bool = False) -> str:
    """功能：定位 YOLO 权重：优先 $DATA/weights，其次 CWD / Ultralytics 缓存名。

    逻辑：若 weights_root/name 存在则返回该绝对路径；否则返回 name 让
    ultralytics 自己下载到其 cache。
    """
    fname = name or _model_name(smoke=smoke)
    local = weights_root() / fname
    if local.is_file() or local.is_symlink():
        return str(local.resolve())
    return fname


def load_yolo_template(kind: str = "syrip") -> dict[str, Any]:
    """功能：读取仓库内 YOLO yaml 模板。

    逻辑：kind=syrip -> syrip.yaml；kind=smoke -> syrip-smoke.yaml。
    """
    mapping = {"syrip": "syrip.yaml", "smoke": "syrip-smoke.yaml"}
    fname = mapping.get(kind, kind if kind.endswith(".yaml") else f"{kind}.yaml")
    path = YOLO_CFG_DIR / fname
    if not path.is_file():
        raise FileNotFoundError(f"找不到 YOLO 配置模板: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_runtime_yaml(kind: str = "syrip", dest: str | Path | None = None) -> Path:
    """功能：把模板中的 path 改成 BABYWATCHER_DATA 下的真实根，写出运行时 yaml。

    逻辑：
      syrip  -> path = $DATA/syrip/yolo  （由导出脚本生成 images/labels）
      smoke  -> path = $DATA/syrip/smoke
    若 dest 为空则写到 $DATA/results/yolo/_runtime_<kind>.yaml。
    """
    cfg = load_yolo_template(kind)
    if kind in ("smoke", "syrip-smoke"):
        cfg["path"] = str(smoke_root())
    else:
        cfg["path"] = str(syrip_root() / "yolo")
    if dest is None:
        dest = results_root() / "yolo" / f"_runtime_{kind}.yaml"
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return dest


def _require_ultralytics():
    """功能：导入 ultralytics.YOLO，缺失时给出中文安装提示。

    逻辑：ImportError 则 raise RuntimeError，避免脚本堆栈难读。
    """
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "未安装 ultralytics。请先: pip install -r requirements-cpu.txt"
        ) from e
    return YOLO


def train(
    kind: str = "syrip",
    epochs: int = 50,
    batch: int = 8,
    imgsz: int = 640,
    device: str | None = None,
    model: str | None = None,
    workers: int | None = None,
    project: str | Path | None = None,
    name: str = "train",
    extra: dict[str, Any] | None = None,
) -> Any:
    """功能：启动 YOLO pose 训练。

    逻辑：写 runtime yaml -> YOLO(model).train(data=..., device=...)。
    smoke 时默认 epochs=1/batch=1/imgsz=320/workers=0（可由参数覆盖）。
    """
    YOLO = _require_ultralytics()
    smoke = kind in ("smoke", "syrip-smoke")
    if smoke:
        epochs = extra.get("epochs", 1) if extra and "epochs" in extra else (epochs if epochs != 50 else 1)
        batch = 1 if batch == 8 else batch
        imgsz = 320 if imgsz == 640 else imgsz
        if workers is None:
            workers = 0
    if workers is None:
        workers = 4
    device = device or _device()
    yaml_path = write_runtime_yaml(kind="smoke" if smoke else "syrip")
    weights = resolve_model_path(model, smoke=smoke)
    project = Path(project) if project else (results_root() / "yolo")
    project.mkdir(parents=True, exist_ok=True)
    model_obj = YOLO(weights)
    kwargs = dict(
        data=str(yaml_path),
        epochs=int(epochs),
        batch=int(batch),
        imgsz=int(imgsz),
        device=device,
        workers=int(workers),
        project=str(project),
        name=name,
        exist_ok=True,
    )
    if extra:
        kwargs.update(extra)
    return model_obj.train(**kwargs)


def val(
    kind: str = "syrip",
    model: str | None = None,
    device: str | None = None,
    imgsz: int = 640,
    project: str | Path | None = None,
    name: str = "val",
) -> Any:
    """功能：在对应划分上做 YOLO pose 验证。

    逻辑：加载权重后 model.val(data=runtime yaml)。
    """
    YOLO = _require_ultralytics()
    smoke = kind in ("smoke", "syrip-smoke")
    yaml_path = write_runtime_yaml(kind="smoke" if smoke else "syrip")
    weights = resolve_model_path(model, smoke=smoke)
    project = Path(project) if project else (results_root() / "yolo")
    model_obj = YOLO(weights)
    return model_obj.val(
        data=str(yaml_path),
        device=device or _device(),
        imgsz=imgsz if not smoke else min(imgsz, 320),
        project=str(project),
        name=name,
        exist_ok=True,
    )


def predict(
    source: str | Path,
    model: str | None = None,
    device: str | None = None,
    imgsz: int = 640,
    save: bool = True,
    project: str | Path | None = None,
    name: str = "predict",
) -> Any:
    """功能：对图像 / 目录跑 YOLO pose 推理。

    逻辑：YOLO.predict；输出写到 $DATA/results/yolo/<name>。
    """
    YOLO = _require_ultralytics()
    weights = resolve_model_path(model, smoke=False)
    project = Path(project) if project else (results_root() / "yolo")
    model_obj = YOLO(weights)
    return model_obj.predict(
        source=str(source),
        device=device or _device(),
        imgsz=imgsz,
        save=save,
        project=str(project),
        name=name,
        exist_ok=True,
    )
