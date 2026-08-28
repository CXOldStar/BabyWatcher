"""划分文件读写与 smoke 抽样。"""
from __future__ import annotations
import random
from pathlib import Path
from typing import Sequence
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLITS_DIR = REPO_ROOT / "configs" / "splits"
def load_ids(path):
    """功能：读取 txt 划分。逻辑：跳过空行与 # 注释。"""
    p = Path(path)
    ids = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"): continue
        ids.append(s.split()[0])
    return ids
def save_ids(path, ids, header=None):
    """功能：写 txt 划分。"""
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    chunks = []
    if header:
        for h in header.strip().splitlines():
            chunks.append(h if h.startswith("#") else f"# {h}")
    chunks.extend(str(i) for i in ids); chunks.append("")
    p.write_text("\n".join(chunks), encoding="utf-8")
def make_smoke(train_ids, n=8, seed=0):
    """功能：从训练 id 抽 n 条。逻辑：Random(seed).sample。"""
    ids = list(train_ids)
    if n <= 0 or not ids: return []
    rng = random.Random(seed)
    if len(ids) <= n:
        rng.shuffle(ids); return ids
    return rng.sample(ids, n)
def split_path(name, splits_dir=None):
    d = Path(splits_dir) if splits_dir else DEFAULT_SPLITS_DIR
    fname = name if name.endswith(".txt") else f"{name}.txt"
    return d / fname
def load_named_split(name, splits_dir=None):
    """功能：按短名加载划分。"""
    return load_ids(split_path(name, splits_dir=splits_dir))
